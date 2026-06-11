"""İletişimli MAPPO (Faz 3) — RIAL tarzı ayrık mesaj kanalı.

Her ajan her adım bir sembol yayar; diğer ajanlar bunu BİR SONRAKİ adımın
gözlemine eklenmiş one-hot olarak duyar. Mesaj, çevre eylemi gibi politika
gradyanıyla (ödülden) öğrenilir. `use_comm=False` ile kanal susturulur
(temiz no-comm ablasyonu — mimari aynı, yalnız mesajlar duyulmaz).

Mesaj zamanlaması: t anında yayılan sembol t+1'de duyulur (tek adım gecikme).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import CommunicativeActorCritic
from .utils import compute_gae, ppo_clip_loss, symbol_entropy


@dataclass
class CommMAPPOConfig:
    rollout_steps: int = 2048
    epochs: int = 10
    minibatch_size: int = 512
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01      # eylem entropisi
    msg_entropy_coef: float = 0.05  # mesaj entropisi (keşif için daha yüksek)
    max_grad_norm: float = 0.5
    device: str = "cpu"


class CommMAPPOTrainer:
    def __init__(
        self,
        env,
        model: CommunicativeActorCritic,
        vocab_size: int,
        config: CommMAPPOConfig | None = None,
        use_comm: bool = True,
        seed: int = 0,
    ) -> None:
        self.env = env
        self.cfg = config or CommMAPPOConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.np_rng = np.random.default_rng(seed)
        self.N = env.n_agents
        self.V = vocab_size
        self.use_comm = use_comm
        self.aug_obs_dim = model.aug_obs_dim   # tek doğruluk kaynağı ağın kendisi
        self._eye = torch.eye(self.N, device=self.device)

        self._obs = self.env.reset()
        self._gstate = self.env.get_global_state()
        self._last_msg = np.zeros(self.N, dtype=np.int64)   # önceki adım sembolleri

        self._ep_return = np.zeros(self.N, dtype=np.float64)
        self._ep_len = 0
        self._ep_stock_sum = 0.0
        self._ep_starve_sum = 0.0
        self.recent_returns: list[float] = []
        self.recent_stock: list[float] = []
        self.recent_starve: list[float] = []
        self.recent_msg_entropy: list[float] = []

    def _augment(self, env_obs: np.ndarray) -> np.ndarray:
        """Çevre gözlemine diğer ajanların önceki sembollerini (one-hot) ekle."""
        aug = np.zeros((self.N, self.aug_obs_dim), dtype=np.float32)
        aug[:, : self.env.obs_dim] = env_obs
        if self.use_comm:
            for i in range(self.N):
                slot = self.env.obs_dim
                for j in range(self.N):
                    if j == i:
                        continue
                    aug[i, slot + self._last_msg[j]] = 1.0
                    slot += self.V
        return aug

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        T, N = self.cfg.rollout_steps, self.N
        aug_buf = np.zeros((T, N, self.aug_obs_dim), dtype=np.float32)
        g_buf = np.zeros((T, self.env.global_dim), dtype=np.float32)
        act_buf = np.zeros((T, N), dtype=np.int64)
        msg_buf = np.zeros((T, N), dtype=np.int64)
        alogp_buf = np.zeros((T, N), dtype=np.float32)
        mlogp_buf = np.zeros((T, N), dtype=np.float32)
        rew_buf = np.zeros((T, N), dtype=np.float32)
        val_buf = np.zeros((T, N), dtype=np.float32)
        done_buf = np.zeros(T, dtype=np.float32)

        for t in range(T):
            aug = self._augment(self._obs)
            aug_t = torch.as_tensor(aug, dtype=torch.float32, device=self.device)
            g_t = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).unsqueeze(0).expand(N, -1)
            with torch.no_grad():
                action, alogp, message, mlogp = self.model.act(aug_t)
                value = self.model.get_value(g_t, self._eye)
            actions = action.cpu().numpy()
            messages = message.cpu().numpy()
            next_obs, rewards, done, info = self.env.step(actions)

            aug_buf[t] = aug
            g_buf[t] = self._gstate
            act_buf[t] = actions
            msg_buf[t] = messages
            alogp_buf[t] = alogp.cpu().numpy()
            mlogp_buf[t] = mlogp.cpu().numpy()
            rew_buf[t] = rewards
            val_buf[t] = value.cpu().numpy()
            done_buf[t] = float(done)

            self._ep_return += rewards
            self._ep_len += 1
            self._ep_stock_sum += info["stock"]
            self._ep_starve_sum += info["starving"] / N
            self._last_msg = messages              # t'de yayılan, t+1'de duyulur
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
                self._last_msg = np.zeros(N, dtype=np.int64)

        # mesaj sembol dağılımının entropisi (kanal canlı/çeşitli mi?)
        self.recent_msg_entropy.append(symbol_entropy(msg_buf, self.V))

        with torch.no_grad():
            g_last = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).unsqueeze(0).expand(N, -1)
            last_value = self.model.get_value(g_last, self._eye).cpu().numpy()

        adv_buf, ret_buf = compute_gae(
            rew_buf, val_buf, (1.0 - done_buf)[:, None], last_value,
            self.cfg.gamma, self.cfg.gae_lambda,
        )

        return {
            "aug": torch.as_tensor(aug_buf.reshape(T * N, -1), device=self.device),
            "global": torch.as_tensor(np.repeat(g_buf, N, axis=0), device=self.device),
            "onehot": self._eye.repeat(T, 1),
            "actions": torch.as_tensor(act_buf.reshape(T * N), device=self.device),
            "messages": torch.as_tensor(msg_buf.reshape(T * N), device=self.device),
            "alogp": torch.as_tensor(alogp_buf.reshape(T * N), device=self.device),
            "mlogp": torch.as_tensor(mlogp_buf.reshape(T * N), device=self.device),
            "advantages": torch.as_tensor(adv_buf.reshape(T * N), device=self.device),
            "returns": torch.as_tensor(ret_buf.reshape(T * N), device=self.device),
        }

    def update(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        aug, gstate, onehot = batch["aug"], batch["global"], batch["onehot"]
        actions, messages = batch["actions"], batch["messages"]
        old_alogp, old_mlogp = batch["alogp"], batch["mlogp"]
        returns, advantages = batch["returns"], batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        B = aug.shape[0]
        idx = np.arange(B)
        stats = {"act_entropy": 0.0, "msg_entropy": 0.0, "value_loss": 0.0}
        n_updates = 0

        for _ in range(self.cfg.epochs):
            self.np_rng.shuffle(idx)
            for start in range(0, B, self.cfg.minibatch_size):
                mb = torch.as_tensor(idx[start:start + self.cfg.minibatch_size], device=self.device)
                a_logp, a_ent, m_logp, m_ent, value = self.model.evaluate(
                    aug[mb], actions[mb], messages[mb], gstate[mb], onehot[mb]
                )
                mb_adv = advantages[mb]

                a_loss = ppo_clip_loss(a_logp, old_alogp[mb], mb_adv, self.cfg.clip_eps)
                value_loss = (value - returns[mb]).pow(2).mean()
                loss = a_loss + self.cfg.value_coef * value_loss - self.cfg.entropy_coef * a_ent.mean()

                if self.use_comm:
                    m_loss = ppo_clip_loss(m_logp, old_mlogp[mb], mb_adv, self.cfg.clip_eps)
                    loss = loss + m_loss - self.cfg.msg_entropy_coef * m_ent.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                stats["act_entropy"] += a_ent.mean().item()
                stats["msg_entropy"] += m_ent.mean().item()
                stats["value_loss"] += value_loss.item()
                n_updates += 1

        for k in stats:
            stats[k] /= max(n_updates, 1)
        return stats
