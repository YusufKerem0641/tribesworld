"""Vektörize MAPPO (CTDE): M paralel ortamdan toplu rollout + PPO güncellemesi.

Her (zaman, env, ajan) bir eğitim örneğidir; ağ çağrıları (M*N) boyutlu
büyük batch'lerde yapılır (GPU verimli). Avantajlar GAE ile, politika
kırpılmış PPO hedefiyle güncellenir (Schulman 2017; CTDE: Lowe 2017).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import CentralizedActorCritic
from .utils import compute_gae, ppo_clip_loss


@dataclass
class VecMAPPOConfig:
    steps_per_env: int = 128
    epochs: int = 4
    minibatch_size: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    device: str = "cpu"


class VecMAPPOTrainer:
    def __init__(
        self,
        vec_env,
        model: CentralizedActorCritic,
        config: VecMAPPOConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.env = vec_env
        self.cfg = config or VecMAPPOConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.np_rng = np.random.default_rng(seed)
        self.M = vec_env.n_envs
        self.N = vec_env.n_agents
        self._eye = torch.eye(self.N, device=self.device)
        self._eye_MN = self._eye.repeat(self.M, 1)

        self._obs = vec_env.reset()
        self._gstate = vec_env.get_global_state()

        self._ep_return = np.zeros((self.M, self.N), dtype=np.float64)
        self._ep_len = np.zeros(self.M, dtype=np.int64)
        self._ep_metric_sums: dict[str, np.ndarray] = {}
        self.recent_returns: list[float] = []
        self.recent_metrics: dict[str, list[float]] = {}

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        T, M, N = self.cfg.steps_per_env, self.M, self.N
        obs_buf = np.zeros((T, M, N, self.env.obs_dim), dtype=np.float32)
        g_buf = np.zeros((T, M, self.env.global_dim), dtype=np.float32)
        act_buf = np.zeros((T, M, N), dtype=np.int64)
        logp_buf = np.zeros((T, M, N), dtype=np.float32)
        rew_buf = np.zeros((T, M, N), dtype=np.float32)
        val_buf = np.zeros((T, M, N), dtype=np.float32)
        done_buf = np.zeros((T, M), dtype=np.float32)

        for t in range(T):
            obs_flat = torch.as_tensor(self._obs.reshape(M * N, -1), dtype=torch.float32, device=self.device)
            g_flat = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).repeat_interleave(N, dim=0)
            with torch.no_grad():
                action, logp = self.model.act(obs_flat)
                value = self.model.get_value(g_flat, self._eye_MN)
            actions = action.cpu().numpy().reshape(M, N)
            next_obs, rewards, dones, info = self.env.step(actions)

            obs_buf[t] = self._obs
            g_buf[t] = self._gstate
            act_buf[t] = actions
            logp_buf[t] = logp.cpu().numpy().reshape(M, N)
            rew_buf[t] = rewards
            val_buf[t] = value.cpu().numpy().reshape(M, N)
            done_buf[t] = dones

            self._ep_return += rewards
            self._ep_len += 1
            for key, val in info.items():
                if key not in self._ep_metric_sums:
                    self._ep_metric_sums[key] = np.zeros(self.M, dtype=np.float64)
                    self.recent_metrics[key] = []
                self._ep_metric_sums[key] += val
            self._obs = next_obs
            self._gstate = self.env.get_global_state()
            for m in np.flatnonzero(dones):
                self.recent_returns.append(float(self._ep_return[m].mean()))
                for key, sums in self._ep_metric_sums.items():
                    self.recent_metrics[key].append(sums[m] / self._ep_len[m])
                    sums[m] = 0.0
                self._ep_return[m] = 0.0
                self._ep_len[m] = 0

        with torch.no_grad():
            g_flat = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).repeat_interleave(N, dim=0)
            last_value = self.model.get_value(g_flat, self._eye_MN).cpu().numpy().reshape(M, N)

        nonterminal = (1.0 - done_buf)[:, :, None]
        adv_buf, ret_buf = compute_gae(
            rew_buf, val_buf, nonterminal, last_value, self.cfg.gamma, self.cfg.gae_lambda
        )

        B = T * M * N
        g_rep = np.repeat(g_buf[:, :, None, :], N, axis=2).reshape(B, -1)
        return {
            "obs": torch.as_tensor(obs_buf.reshape(B, -1), device=self.device),
            "global": torch.as_tensor(g_rep, device=self.device),
            "onehot": self._eye.repeat(T * M, 1),
            "actions": torch.as_tensor(act_buf.reshape(B), device=self.device),
            "logp": torch.as_tensor(logp_buf.reshape(B), device=self.device),
            "advantages": torch.as_tensor(adv_buf.reshape(B), device=self.device),
            "returns": torch.as_tensor(ret_buf.reshape(B), device=self.device),
        }

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs, gstate, onehot = batch["obs"], batch["global"], batch["onehot"]
        actions, old_logp = batch["actions"], batch["logp"]
        returns, advantages = batch["returns"], batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        B = obs.shape[0]
        idx = np.arange(B)
        stats = {"act_entropy": 0.0, "value_loss": 0.0}
        n_updates = 0

        for _ in range(self.cfg.epochs):
            self.np_rng.shuffle(idx)
            for start in range(0, B, self.cfg.minibatch_size):
                mb = torch.as_tensor(idx[start:start + self.cfg.minibatch_size], device=self.device)
                logp, entropy, value = self.model.evaluate(obs[mb], actions[mb], gstate[mb], onehot[mb])

                policy_loss = ppo_clip_loss(logp, old_logp[mb], advantages[mb], self.cfg.clip_eps)
                value_loss = (value - returns[mb]).pow(2).mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                stats["act_entropy"] += entropy.mean().item()
                stats["value_loss"] += value_loss.item()
                n_updates += 1

        for k in stats:
            stats[k] /= max(n_updates, 1)
        return stats
