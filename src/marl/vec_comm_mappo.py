"""Vektörize iki-başlı MAPPO — tek trainer, iki mod (eski vec_bargain bununla birleşti).

İkinci kategorik başın anlamı moda göre değişir:
  mode="message": RIAL tarzı sembol. t'de yayılan, t+1'de diğer ajanların
                  gözlemine one-hot eklenir (augment). use_comm=False ile
                  kanal susturulur (temiz no-comm ablasyonu).
  mode="offer":   bağlayıcı takas teklifi. Gözleme eklenmez (eş zamanlı eylem);
                  doğrudan env.step(actions, offers)'a gider.

Her (zaman, env, ajan) bir eğitim örneği; ağ çağrıları (M*N) batch'lerinde
yapılır (GPU verimli). GAE/clip-loss/entropi yardımcıları utils'te paylaşılır.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .networks import CommunicativeActorCritic
from .utils import compute_gae, ppo_clip_loss, symbol_entropy


@dataclass
class VecCommMAPPOConfig:
    steps_per_env: int = 128       # her ortamdan toplanan adım (toplam = steps*M*N örnek)
    epochs: int = 4
    minibatch_size: int = 2048
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    value_coef: float = 0.5
    entropy_coef: float = 0.01     # eylem entropisi
    msg_entropy_coef: float = 0.05  # ikinci başın (mesaj/teklif) entropisi
    max_grad_norm: float = 0.5
    device: str = "cpu"


class VecCommMAPPOTrainer:
    def __init__(
        self,
        vec_env,
        model: CommunicativeActorCritic,
        vocab_size: int,
        config: VecCommMAPPOConfig | None = None,
        use_comm: bool = True,
        mode: str = "message",
        seed: int = 0,
    ) -> None:
        assert mode in ("message", "offer")
        self.env = vec_env
        self.cfg = config or VecCommMAPPOConfig()
        self.device = torch.device(self.cfg.device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        self.np_rng = np.random.default_rng(seed)
        self.M = vec_env.n_envs
        self.N = vec_env.n_agents
        self.V = vocab_size
        self.mode = mode
        self.use_comm = use_comm
        self._second_head_live = (mode == "offer") or use_comm
        # tek doğruluk kaynağı ağın kendisi: trainer aynı boyutu yeniden türetmez
        self.aug_obs_dim = model.aug_obs_dim
        expected = vec_env.obs_dim + ((self.N - 1) * vocab_size if mode == "message" else 0)
        assert self.aug_obs_dim == expected, (
            f"model.aug_obs_dim={self.aug_obs_dim} != beklenen {expected} (mode={mode})"
        )
        self._eye = torch.eye(self.N, device=self.device)
        self._eye_MN = self._eye.repeat(self.M, 1)
        # mesaj one-hot gather tabloları (message modu): i için j!=i artan sırada
        self._eye_V = np.eye(self.V, dtype=np.float32)
        self._gather_idx = np.array(
            [[j for j in range(self.N) if j != i] for i in range(self.N)], dtype=np.int64
        )

        self._obs = vec_env.reset()
        self._gstate = vec_env.get_global_state()
        self._last_msg = np.zeros((self.M, self.N), dtype=np.int64)

        self._ep_return = np.zeros((self.M, self.N), dtype=np.float64)
        self._ep_len = np.zeros(self.M, dtype=np.int64)
        self._ep_metric_sums: dict[str, np.ndarray] = {}   # info'daki skaler metrikler
        self.recent_returns: list[float] = []
        self.recent_metrics: dict[str, list[float]] = {}   # bölüm-ortalaması metrikler
        self.recent_msg_entropy: list[float] = []
        self.recent_offer_mean: list[float] = []           # yalnız offer modunda dolar

    def _augment(self, env_obs: np.ndarray) -> np.ndarray:
        """(M,N,obs) -> (M,N,aug): diğerlerinin önceki sembolleri one-hot eklenir.
        Vektörize: Python döngüsü yok (eski O(M*N^2) döngünün yerine gather)."""
        if self.mode == "offer":
            return env_obs
        aug = np.zeros((self.M, self.N, self.aug_obs_dim), dtype=np.float32)
        aug[:, :, : self.env.obs_dim] = env_obs
        if self.use_comm:
            oh = self._eye_V[self._last_msg]                       # (M, N, V)
            aug[:, :, self.env.obs_dim:] = oh[:, self._gather_idx].reshape(
                self.M, self.N, (self.N - 1) * self.V
            )
        return aug

    def collect_rollout(self) -> dict[str, torch.Tensor]:
        T, M, N = self.cfg.steps_per_env, self.M, self.N
        aug_buf = np.zeros((T, M, N, self.aug_obs_dim), dtype=np.float32)
        g_buf = np.zeros((T, M, self.env.global_dim), dtype=np.float32)
        act_buf = np.zeros((T, M, N), dtype=np.int64)
        msg_buf = np.zeros((T, M, N), dtype=np.int64)
        alogp_buf = np.zeros((T, M, N), dtype=np.float32)
        mlogp_buf = np.zeros((T, M, N), dtype=np.float32)
        rew_buf = np.zeros((T, M, N), dtype=np.float32)
        val_buf = np.zeros((T, M, N), dtype=np.float32)
        done_buf = np.zeros((T, M), dtype=np.float32)

        for t in range(T):
            aug = self._augment(self._obs)
            aug_flat = torch.as_tensor(aug.reshape(M * N, -1), dtype=torch.float32, device=self.device)
            g_flat = torch.as_tensor(self._gstate, dtype=torch.float32, device=self.device).repeat_interleave(N, dim=0)
            with torch.no_grad():
                action, alogp, message, mlogp = self.model.act(aug_flat)
                value = self.model.get_value(g_flat, self._eye_MN)
            actions = action.cpu().numpy().reshape(M, N)
            messages = message.cpu().numpy().reshape(M, N)
            if self.mode == "offer":
                next_obs, rewards, dones, info = self.env.step(actions, messages)
            else:
                next_obs, rewards, dones, info = self.env.step(actions)

            aug_buf[t] = aug
            g_buf[t] = self._gstate
            act_buf[t] = actions
            msg_buf[t] = messages
            alogp_buf[t] = alogp.cpu().numpy().reshape(M, N)
            mlogp_buf[t] = mlogp.cpu().numpy().reshape(M, N)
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
            self._last_msg = messages
            self._obs = next_obs
            self._gstate = self.env.get_global_state()
            for m in np.flatnonzero(dones):        # done seyrek; M-genis tarama yerine
                self.recent_returns.append(float(self._ep_return[m].mean()))
                for key, sums in self._ep_metric_sums.items():
                    self.recent_metrics[key].append(sums[m] / self._ep_len[m])
                    sums[m] = 0.0
                self._ep_return[m] = 0.0
                self._ep_len[m] = 0
                self._last_msg[m] = 0              # bölüm bitti -> mesaj belleğini sıfırla

        self.recent_msg_entropy.append(symbol_entropy(msg_buf, self.V))
        if self.mode == "offer":
            self.recent_offer_mean.append(float(msg_buf.mean()))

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
            "aug": torch.as_tensor(aug_buf.reshape(B, -1), device=self.device),
            "global": torch.as_tensor(g_rep, device=self.device),
            "onehot": self._eye.repeat(T * M, 1),
            "actions": torch.as_tensor(act_buf.reshape(B), device=self.device),
            "messages": torch.as_tensor(msg_buf.reshape(B), device=self.device),
            "alogp": torch.as_tensor(alogp_buf.reshape(B), device=self.device),
            "mlogp": torch.as_tensor(mlogp_buf.reshape(B), device=self.device),
            "advantages": torch.as_tensor(adv_buf.reshape(B), device=self.device),
            "returns": torch.as_tensor(ret_buf.reshape(B), device=self.device),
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

                if self._second_head_live:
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
