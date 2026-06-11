"""Sıfırdan PPO (Proximal Policy Optimization) — tek ajan, Faz 1.

Schulman et al. 2017. GAE ile avantaj kestirimi, kırpılmış (clipped)
surrogate hedefi, değer kaybı ve entropi bonusu. Çok ajanlı fazda bu
çekirdek CTDE (merkezî kritik) ile genişletilecek.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import ActorCritic
from .utils import compute_gae, ppo_clip_loss


@dataclass
class PPOConfig:
    rollout_steps: int = 2048
    epochs: int = 10
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    device: str = "cpu"


class PPOTrainer:
    """Tek ortamdan rollout toplar, PPO ile günceller.

    Rollout'lar bölüm (episode) sınırını aşarak sürer; done olunca ortam
    sıfırlanır ama toplama devam eder (standart aktör-kritik akışı)."""

    def __init__(self, env, model: ActorCritic, config: PPOConfig | None = None, seed: int = 0) -> None:
        self.env = env
        self.cfg = config or PPOConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.np_rng = np.random.default_rng(seed)

        self._obs = self.env.reset()
        # tamamlanan bölüm istatistikleri (loglama için)
        self._ep_return = 0.0
        self._ep_len = 0
        self.recent_returns: list[float] = []
        self.recent_lengths: list[float] = []

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        T = self.cfg.rollout_steps
        obs_buf = np.zeros((T, self.env.obs_dim), dtype=np.float32)
        act_buf = np.zeros(T, dtype=np.int64)
        logp_buf = np.zeros(T, dtype=np.float32)
        rew_buf = np.zeros(T, dtype=np.float32)
        val_buf = np.zeros(T, dtype=np.float32)
        done_buf = np.zeros(T, dtype=np.float32)

        for t in range(T):
            obs_t = torch.as_tensor(self._obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action, logp, value = self.model.act(obs_t)
            a = int(action.item())
            next_obs, reward, done, _ = self.env.step(a)

            obs_buf[t] = self._obs
            act_buf[t] = a
            logp_buf[t] = logp.item()
            rew_buf[t] = reward
            val_buf[t] = value.item()
            done_buf[t] = float(done)

            self._ep_return += reward
            self._ep_len += 1
            self._obs = next_obs
            if done:
                self.recent_returns.append(self._ep_return)
                self.recent_lengths.append(float(self._ep_len))
                self._ep_return = 0.0
                self._ep_len = 0
                self._obs = self.env.reset()

        # son durumun değeri ile bootstrap
        with torch.no_grad():
            last_obs = torch.as_tensor(self._obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            _, last_value = self.model.forward(last_obs)
        adv_buf, ret_buf = compute_gae(
            rew_buf, val_buf, 1.0 - done_buf, float(last_value.item()),
            self.cfg.gamma, self.cfg.gae_lambda,
        )

        return {
            "obs": torch.as_tensor(obs_buf, device=self.device),
            "actions": torch.as_tensor(act_buf, device=self.device),
            "logp": torch.as_tensor(logp_buf, device=self.device),
            "advantages": torch.as_tensor(adv_buf, device=self.device),
            "returns": torch.as_tensor(ret_buf, device=self.device),
        }

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        obs = batch["obs"]
        actions = batch["actions"]
        old_logp = batch["logp"]
        returns = batch["returns"]
        advantages = batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T = obs.shape[0]
        idx = np.arange(T)
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
        n_updates = 0

        for _ in range(self.cfg.epochs):
            self.np_rng.shuffle(idx)
            for start in range(0, T, self.cfg.minibatch_size):
                mb = torch.as_tensor(idx[start:start + self.cfg.minibatch_size], device=self.device)
                new_logp, entropy, value = self.model.evaluate(obs[mb], actions[mb])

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
