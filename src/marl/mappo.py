"""Çok ajanlı PPO (MAPPO) — CTDE + parameter sharing, Faz 2.

Tek paylaşımlı aktör (yerel gözlem) + merkezî kritik (küresel durum + ajan
one-hot). Her (zaman, ajan) çifti bir eğitim örneği; avantajlar ajan başına
ayrı GAE ile hesaplanır. Lowe 2017 (CTDE) + Schulman 2017 (PPO).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import CentralizedActorCritic
from .utils import compute_gae, ppo_clip_loss


@dataclass
class MAPPOConfig:
    rollout_steps: int = 2048
    epochs: int = 10
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    device: str = "cpu"


class MAPPOTrainer:
    def __init__(
        self, env, model: CentralizedActorCritic, config: MAPPOConfig | None = None, seed: int = 0
    ) -> None:
        self.env = env
        self.cfg = config or MAPPOConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.np_rng = np.random.default_rng(seed)
        self.N = env.n_agents
        self._eye = torch.eye(self.N, device=self.device)   # sabit ajan one-hot'ları

        self._obs = self.env.reset()
        self._gstate = self.env.get_global_state()
        # tamamlanan bölüm istatistikleri
        self._ep_return = np.zeros(self.N, dtype=np.float64)
        self._ep_len = 0
        self._ep_stock_sum = 0.0
        self._ep_starve_sum = 0.0
        self.recent_returns: list[float] = []
        self.recent_stock: list[float] = []
        self.recent_starve: list[float] = []

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        T, N = self.cfg.rollout_steps, self.N
        obs_buf = np.zeros((T, N, self.env.obs_dim), dtype=np.float32)
        g_buf = np.zeros((T, self.env.global_dim), dtype=np.float32)
        act_buf = np.zeros((T, N), dtype=np.int64)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        rew_buf = np.zeros((T, N), dtype=np.float32)
        val_buf = np.zeros((T, N), dtype=np.float32)
        done_buf = np.zeros(T, dtype=np.float32)

        for t in range(T):
            obs_t = torch.as_tensor(self._obs, dtype=torch.float32, device=self.device)
            g_t = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).unsqueeze(0).expand(N, -1)
            with torch.no_grad():
                action, logp = self.model.act(obs_t)
                value = self.model.get_value(g_t, self._eye)
            actions = action.cpu().numpy()
            next_obs, rewards, done, info = self.env.step(actions)

            obs_buf[t] = self._obs
            g_buf[t] = self._gstate
            act_buf[t] = actions
            logp_buf[t] = logp.cpu().numpy()
            rew_buf[t] = rewards
            val_buf[t] = value.cpu().numpy()
            done_buf[t] = float(done)

            self._ep_return += rewards
            self._ep_len += 1
            self._ep_stock_sum += info["stock"]
            self._ep_starve_sum += info["starving"] / N
            self._obs = next_obs
            self._gstate = self.env.get_global_state()
            if done:
                self.recent_returns.append(float(self._ep_return.mean()))
                self.recent_stock.append(self._ep_stock_sum / self._ep_len)
                self.recent_starve.append(self._ep_starve_sum / self._ep_len)
                self._ep_return[:] = 0.0
                self._ep_len = 0
                self._ep_stock_sum = 0.0
                self._ep_starve_sum = 0.0
                self._obs = self.env.reset()
                self._gstate = self.env.get_global_state()

        with torch.no_grad():
            g_last = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).unsqueeze(0).expand(N, -1)
            last_value = self.model.get_value(g_last, self._eye).cpu().numpy()

        adv_buf, ret_buf = compute_gae(
            rew_buf, val_buf, (1.0 - done_buf)[:, None], last_value,
            self.cfg.gamma, self.cfg.gae_lambda,
        )

        return {
            "obs": torch.as_tensor(obs_buf.reshape(T * N, -1), device=self.device),
            "global": torch.as_tensor(np.repeat(g_buf, N, axis=0), device=self.device),
            "onehot": self._eye.repeat(T, 1),
            "actions": torch.as_tensor(act_buf.reshape(T * N), device=self.device),
            "logp": torch.as_tensor(logp_buf.reshape(T * N), device=self.device),
            "advantages": torch.as_tensor(adv_buf.reshape(T * N), device=self.device),
            "returns": torch.as_tensor(ret_buf.reshape(T * N), device=self.device),
        }

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs, gstate, onehot = batch["obs"], batch["global"], batch["onehot"]
        actions, old_logp = batch["actions"], batch["logp"]
        returns, advantages = batch["returns"], batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        B = obs.shape[0]
        idx = np.arange(B)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        n_updates = 0

        for _ in range(self.cfg.epochs):
            self.np_rng.shuffle(idx)
            for start in range(0, B, self.cfg.minibatch_size):
                mb = torch.as_tensor(idx[start:start + self.cfg.minibatch_size], device=self.device)
                new_logp, entropy, value = self.model.evaluate(obs[mb], actions[mb], gstate[mb], onehot[mb])

                policy_loss = ppo_clip_loss(new_logp, old_logp[mb], advantages[mb], self.cfg.clip_eps)
                value_loss = (value - returns[mb]).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                stats["policy_loss"] += policy_loss.item()
                stats["value_loss"] += value_loss.item()
                stats["entropy"] += entropy_loss.item()
                n_updates += 1

        for k in stats:
            stats[k] /= max(n_updates, 1)
        return stats
