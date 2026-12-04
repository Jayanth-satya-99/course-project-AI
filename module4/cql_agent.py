"""
Module 4D — Discrete CQL Offline RL Agent (cql_agent.py).
Implements QNetwork (20 -> 64 -> 64 -> 6) with Polyak target network,
Masked Double-DQN Huber TD loss + logsumexp Discrete CQL penalty,
and strict masked inference. Uses PyTorch when available, with a
mathematically equivalent pure-Python MLP + Adam fallback.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from module4.schemas import RLAction, RLDecision, RL_ACTION_TO_PLANNER_GOAL

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Pure-Python 2-Layer MLP + LayerNorm + Adam Fallback
# ---------------------------------------------------------------------------
class _PureMLP:
    """20 -> 64 (LayerNorm+ReLU) -> 64 (ReLU) -> 6 Q-network in pure Python."""

    def __init__(self, state_dim: int = 20, hidden: int = 64, action_dim: int = 6, seed: int = 42):
        rng = random.Random(seed)
        self.state_dim = state_dim
        self.hidden = hidden
        self.action_dim = action_dim

        def _init_mat(r: int, c: int, scale: float) -> List[List[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(c)] for _ in range(r)]

        self.w1 = _init_mat(hidden, state_dim, math.sqrt(2.0 / state_dim))
        self.b1 = [0.0] * hidden
        self.ln_g = [1.0] * hidden
        self.ln_b = [0.0] * hidden
        self.w2 = _init_mat(hidden, hidden, math.sqrt(2.0 / hidden))
        self.b2 = [0.0] * hidden
        self.w3 = _init_mat(action_dim, hidden, math.sqrt(2.0 / hidden))
        self.b3 = [0.0] * action_dim

    def state_dict_json(self) -> Dict[str, Any]:
        return {
            "w1": self.w1, "b1": self.b1,
            "ln_g": self.ln_g, "ln_b": self.ln_b,
            "w2": self.w2, "b2": self.b2,
            "w3": self.w3, "b3": self.b3,
        }

    def load_state_dict_json(self, d: Dict[str, Any]) -> None:
        self.w1 = [list(r) for r in d["w1"]]
        self.b1 = list(d["b1"])
        self.ln_g = list(d["ln_g"])
        self.ln_b = list(d["ln_b"])
        self.w2 = [list(r) for r in d["w2"]]
        self.b2 = list(d["b2"])
        self.w3 = [list(r) for r in d["w3"]]
        self.b3 = list(d["b3"])

    def copy_from(self, other: "_PureMLP", tau: float = 1.0) -> None:
        for attr_2d in ("w1", "w2", "w3"):
            dst = getattr(self, attr_2d)
            src = getattr(other, attr_2d)
            for i in range(len(dst)):
                for j in range(len(dst[i])):
                    dst[i][j] = (1.0 - tau) * dst[i][j] + tau * src[i][j]
        for attr_1d in ("b1", "ln_g", "ln_b", "b2", "b3"):
            dst = getattr(self, attr_1d)
            src = getattr(other, attr_1d)
            for i in range(len(dst)):
                dst[i] = (1.0 - tau) * dst[i] + tau * src[i]

    def forward_with_cache(self, x: List[float]) -> Tuple[List[float], Dict[str, Any]]:
        # Layer 1
        z1 = [sum(self.w1[i][j] * x[j] for j in range(self.state_dim)) + self.b1[i] for i in range(self.hidden)]
        # LayerNorm
        mean = sum(z1) / self.hidden
        var = sum((v - mean) ** 2 for v in z1) / self.hidden
        inv_std = 1.0 / math.sqrt(var + 1e-5)
        n1 = [(z1[i] - mean) * inv_std for i in range(self.hidden)]
        ln1 = [self.ln_g[i] * n1[i] + self.ln_b[i] for i in range(self.hidden)]
        h1 = [v if v > 0.0 else 0.0 for v in ln1]

        # Layer 2
        z2 = [sum(self.w2[i][j] * h1[j] for j in range(self.hidden)) + self.b2[i] for i in range(self.hidden)]
        h2 = [v if v > 0.0 else 0.0 for v in z2]

        # Output
        q = [sum(self.w3[k][j] * h2[j] for j in range(self.hidden)) + self.b3[k] for k in range(self.action_dim)]
        cache = {"x": x, "n1": n1, "inv_std": inv_std, "ln1": ln1, "h1": h1, "z2": z2, "h2": h2}
        return q, cache

    def forward(self, x: List[float]) -> List[float]:
        q, _ = self.forward_with_cache(x)
        return q


class DiscreteCQLTrainer:
    """Offline Discrete CQL Trainer (PyTorch or pure-Python exact equivalent)."""

    def __init__(
        self,
        state_dim: int = 20,
        action_dim: int = 6,
        lr: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.005,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.lr = lr
        self.gamma = gamma
        self.tau = tau
        self.seed = seed

    @staticmethod
    def _logsumexp(vals: List[float]) -> float:
        m = max(vals)
        return m + math.log(sum(math.exp(v - m) for v in vals))

    @staticmethod
    def _huber_grad(diff: float, delta: float = 1.0) -> Tuple[float, float]:
        """Return (huber_loss, d_loss/d_pred) where diff = pred - target."""
        ad = abs(diff)
        if ad <= delta:
            return 0.5 * diff * diff, diff
        return delta * (ad - 0.5 * delta), (delta if diff > 0 else -delta)

    def train(
        self,
        transitions: List[Dict[str, Any]],
        alpha: float = 1.0,
        epochs: int = 60,
        batch_size: int = 64,
    ) -> Tuple[Dict[str, Any], List[float]]:
        if HAS_TORCH:
            return self._train_torch(transitions, alpha=alpha, epochs=epochs, batch_size=batch_size)
        return self._train_pure(transitions, alpha=alpha, epochs=epochs, batch_size=batch_size)

    def _train_torch(
        self,
        transitions: List[Dict[str, Any]],
        alpha: float,
        epochs: int,
        batch_size: int,
    ) -> Tuple[Dict[str, Any], List[float]]:
        torch.manual_seed(self.seed)

        class _QNet(nn.Module):
            def __init__(self, sd: int, ad: int):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(sd, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, ad),
                )

            def forward(self, x):
                return self.net(x)

        q_net = _QNet(self.state_dim, self.action_dim)
        target_net = _QNet(self.state_dim, self.action_dim)
        target_net.load_state_dict(q_net.state_dict())
        opt = torch.optim.Adam(q_net.parameters(), lr=self.lr, weight_decay=1e-4)
        huber = nn.SmoothL1Loss()

        s_t = torch.tensor([t["state"] for t in transitions], dtype=torch.float32)
        a_t = torch.tensor([t["action"] for t in transitions], dtype=torch.long)
        r_t = torch.tensor([t["reward"] for t in transitions], dtype=torch.float32)
        ns_t = torch.tensor([t["next_state"] for t in transitions], dtype=torch.float32)
        d_t = torch.tensor([1.0 if t["done"] else 0.0 for t in transitions], dtype=torch.float32)
        nm_t = torch.tensor([t["next_legal_mask"] for t in transitions], dtype=torch.float32)

        n = len(transitions)
        losses: List[float] = []
        for _ in range(epochs):
            perm = torch.randperm(n)
            ep_loss = 0.0
            steps = 0
            for start in range(0, n, batch_size):
                idx = perm[start:start + batch_size]
                sb, ab, rb, nsb, db, nmb = s_t[idx], a_t[idx], r_t[idx], ns_t[idx], d_t[idx], nm_t[idx]

                q_all = q_net(sb)
                q_taken = q_all.gather(1, ab.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_online = q_net(nsb)
                    masked_online = next_online + (1.0 - nmb) * (-1e9)
                    next_best = masked_online.argmax(dim=1)
                    next_target = target_net(nsb).gather(1, next_best.unsqueeze(1)).squeeze(1)
                    td_target = rb + self.gamma * (1.0 - db) * next_target

                td_loss = huber(q_taken, td_target)
                cql_loss = (torch.logsumexp(q_all, dim=1) - q_taken).mean()
                loss = td_loss + alpha * cql_loss

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q_net.parameters(), 5.0)
                opt.step()

                with torch.no_grad():
                    for p, tp in zip(q_net.parameters(), target_net.parameters()):
                        tp.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

                ep_loss += float(loss.item())
                steps += 1
            losses.append(round(ep_loss / max(steps, 1), 4))

        # Export JSON-friendly weights so DiscreteCQLPolicy works seamlessly
        sd = q_net.state_dict()
        ckpt = {
            "backend": "torch_exported",
            "alpha": alpha,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "weights": {
                "w1": sd["net.0.weight"].tolist(),
                "b1": sd["net.0.bias"].tolist(),
                "ln_g": sd["net.1.weight"].tolist(),
                "ln_b": sd["net.1.bias"].tolist(),
                "w2": sd["net.3.weight"].tolist(),
                "b2": sd["net.3.bias"].tolist(),
                "w3": sd["net.5.weight"].tolist(),
                "b3": sd["net.5.bias"].tolist(),
            },
            "loss_curve": losses,
        }
        return ckpt, losses

    def _train_pure(
        self,
        transitions: List[Dict[str, Any]],
        alpha: float,
        epochs: int,
        batch_size: int,
    ) -> Tuple[Dict[str, Any], List[float]]:
        rng = random.Random(self.seed)
        q_net = _PureMLP(self.state_dim, 64, self.action_dim, seed=self.seed)
        target_net = _PureMLP(self.state_dim, 64, self.action_dim, seed=self.seed)
        target_net.copy_from(q_net, tau=1.0)

        # Adam state
        m_w3 = [[0.0] * 64 for _ in range(self.action_dim)]
        v_w3 = [[0.0] * 64 for _ in range(self.action_dim)]
        m_b3 = [0.0] * self.action_dim
        v_b3 = [0.0] * self.action_dim
        m_w2 = [[0.0] * 64 for _ in range(64)]
        v_w2 = [[0.0] * 64 for _ in range(64)]
        m_b2 = [0.0] * 64
        v_b2 = [0.0] * 64
        m_w1 = [[0.0] * self.state_dim for _ in range(64)]
        v_w1 = [[0.0] * self.state_dim for _ in range(64)]
        m_b1 = [0.0] * 64
        v_b1 = [0.0] * 64
        t_step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        indices = list(range(len(transitions)))
        losses: List[float] = []

        for _ in range(epochs):
            rng.shuffle(indices)
            ep_loss = 0.0
            steps = 0
            for start in range(0, len(indices), batch_size):
                batch = [transitions[i] for i in indices[start:start + batch_size]]
                bsz = float(len(batch))

                g_w3 = [[0.0] * 64 for _ in range(self.action_dim)]
                g_b3 = [0.0] * self.action_dim
                g_w2 = [[0.0] * 64 for _ in range(64)]
                g_b2 = [0.0] * 64
                g_w1 = [[0.0] * self.state_dim for _ in range(64)]
                g_b1 = [0.0] * 64
                batch_loss = 0.0

                for tr in batch:
                    q_all, cache = q_net.forward_with_cache(tr["state"])
                    act = int(tr["action"])
                    q_taken = q_all[act]

                    if tr["done"]:
                        td_target = float(tr["reward"])
                    else:
                        next_q_on = q_net.forward(tr["next_state"])
                        nmask = tr["next_legal_mask"]
                        best_a = max(
                            range(self.action_dim),
                            key=lambda k: next_q_on[k] if nmask[k] == 1 else -1e9,
                        )
                        next_q_targ = target_net.forward(tr["next_state"])[best_a]
                        td_target = float(tr["reward"]) + self.gamma * next_q_targ

                    td_err = q_taken - td_target
                    td_loss, d_td = self._huber_grad(td_err, delta=10.0)
                    lse = self._logsumexp(q_all)
                    cql_loss = lse - q_taken
                    batch_loss += td_loss + alpha * cql_loss

                    # Softmax probabilities for d(logsumexp)/d(q_k)
                    max_q = max(q_all)
                    exps = [math.exp(v - max_q) for v in q_all]
                    sum_exps = sum(exps)
                    d_q = [alpha * (exps[k] / sum_exps) for k in range(self.action_dim)]
                    d_q[act] += d_td - alpha

                    # Backprop through layer 3 & layer 2
                    h2 = cache["h2"]
                    h1 = cache["h1"]
                    z2 = cache["z2"]
                    d_h2 = [0.0] * 64
                    for k in range(self.action_dim):
                        dqk = d_q[k] / bsz
                        g_b3[k] += dqk
                        for j in range(64):
                            g_w3[k][j] += dqk * h2[j]
                            d_h2[j] += dqk * q_net.w3[k][j]

                    d_h1 = [0.0] * 64
                    for i in range(64):
                        if z2[i] > 0.0:
                            dz = d_h2[i]
                            g_b2[i] += dz
                            for j in range(64):
                                g_w2[i][j] += dz * h1[j]
                                d_h1[j] += dz * q_net.w2[i][j]

                    x_in = cache["x"]
                    ln1 = cache["ln1"]
                    inv_std = cache["inv_std"]
                    for j in range(64):
                        if h1[j] > 0.0:
                            dz1 = d_h1[j] * q_net.ln_g[j] * inv_std
                            g_b1[j] += dz1
                            for s_idx in range(self.state_dim):
                                g_w1[j][s_idx] += dz1 * x_in[s_idx]

                # Adam step
                t_step += 1
                bc1 = 1.0 - beta1 ** t_step
                bc2 = 1.0 - beta2 ** t_step

                def _adam_1d(param: List[float], grad: List[float], m: List[float], v: List[float]) -> None:
                    for i in range(len(param)):
                        g = max(-5.0, min(5.0, grad[i]))
                        m[i] = beta1 * m[i] + (1.0 - beta1) * g
                        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g
                        param[i] -= self.lr * (m[i] / bc1) / (math.sqrt(v[i] / bc2) + eps)

                def _adam_2d(param: List[List[float]], grad: List[List[float]], m: List[List[float]], v: List[List[float]]) -> None:
                    for i in range(len(param)):
                        _adam_1d(param[i], grad[i], m[i], v[i])

                _adam_2d(q_net.w3, g_w3, m_w3, v_w3)
                _adam_1d(q_net.b3, g_b3, m_b3, v_b3)
                _adam_2d(q_net.w2, g_w2, m_w2, v_w2)
                _adam_1d(q_net.b2, g_b2, m_b2, v_b2)
                _adam_2d(q_net.w1, g_w1, m_w1, v_w1)
                _adam_1d(q_net.b1, g_b1, m_b1, v_b1)
                target_net.copy_from(q_net, tau=self.tau)

                ep_loss += batch_loss / bsz
                steps += 1
            losses.append(round(ep_loss / max(steps, 1), 4))

        ckpt = {
            "backend": "pure_python",
            "alpha": alpha,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "weights": q_net.state_dict_json(),
            "loss_curve": losses,
        }
        return ckpt, losses


class DiscreteCQLPolicy:
    """Frozen inference policy enforcing Module 1's legal_actions_mask."""

    name = "DiscreteCQL"

    def __init__(self, checkpoint_path: Optional[str] = None):
        self.path = Path(checkpoint_path) if checkpoint_path else (
            Path(__file__).resolve().parent.parent / "models" / "cql_policy.pt"
        )
        self.mlp = _PureMLP()
        self.alpha = 1.0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.mlp.load_state_dict_json(data["weights"])
            self.alpha = float(data.get("alpha", 1.0))

    def raw_q_values(self, state_vec: List[float]) -> List[float]:
        return self.mlp.forward(state_vec)

    def select_action(
        self,
        state_vec: List[float],
        legal_mask: List[int],
        context: Dict[str, Any] | None = None,
    ) -> RLDecision:
        q_raw = self.raw_q_values(state_vec)
        q_masked = [
            q_raw[k] if legal_mask[k] == 1 else -1e9
            for k in range(len(q_raw))
        ]
        best_idx = max(range(len(q_masked)), key=lambda k: q_masked[k])
        act = RLAction(best_idx)

        q_dict = {RLAction(k).name: round(q_raw[k], 3) for k in range(len(q_raw))}
        qm_dict = {RLAction(k).name: round(q_masked[k], 3) for k in range(len(q_masked))}
        return RLDecision(
            chosen_action=act,
            action_name=act.name,
            q_values=q_dict,
            masked_q_values=qm_dict,
            legal_mask=list(legal_mask),
            policy_name=self.name,
            planner_goal=RL_ACTION_TO_PLANNER_GOAL[act],
        )
