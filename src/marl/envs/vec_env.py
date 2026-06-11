"""Generic vektörize ortam: M paralel env, toplu reset/step, otomatik yeniden başlatma.

Tüm tek-env sınıflarını (Commons/Trade/Nego) sarar — DummyVecEnv tarzı: env'ler
Python döngüsünde sıralı adımlanır (ucuz numpy); asıl kazanç ağ çağrılarının
(M*N) boyutlu büyük batch'lerde yapılmasından gelir.

- info sözlüğündeki TÜM skaler metrikler generic toplanır (env'e özel key listesi yok).
- done olan env otomatik resetlenir; dönen gözlem yeni bölümün ilkidir.
- reset() bölüm sınırlarını faz kaydırmayla desenkronize eder (lockstep kırılır).
- `last_obs` her zaman güncel gözlemi taşır (renderer/değerlendirici için).
"""
from __future__ import annotations

from typing import Callable

import numpy as np


class VectorizedEnv:
    def __init__(self, n_envs: int, make_env: Callable[[int], object], seed: int = 0) -> None:
        self.envs = [make_env(seed + i) for i in range(n_envs)]
        e0 = self.envs[0]
        self.n_envs = n_envs
        self.n_agents: int = e0.n_agents
        self.obs_dim: int = e0.obs_dim
        self.global_dim: int = e0.global_dim
        self.action_dim: int = e0.action_dim
        self.cfg = e0.cfg
        self._stagger_rng = np.random.default_rng(seed + 99991)
        self.last_obs: np.ndarray | None = None

    def reset(self) -> np.ndarray:
        obs = np.zeros((self.n_envs, self.n_agents, self.obs_dim), dtype=np.float32)
        for m, env in enumerate(self.envs):
            obs[m] = env.reset()
            # faz kaydırma: adım sayacına rastgele ofset -> bölüm sonları desenkronize
            # (env'lerin özel alanına tek noktadan, bilerek dokunuyoruz)
            env._steps = int(self._stagger_rng.integers(self.cfg.max_steps))
        self.last_obs = obs
        return obs

    def step(
        self, actions: np.ndarray, offers: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """actions: (M,N); offers: (M,N) veya None (env destekliyorsa iletilir)."""
        M, N = self.n_envs, self.n_agents
        obs = np.zeros((M, N, self.obs_dim), dtype=np.float32)
        rewards = np.zeros((M, N), dtype=np.float32)
        dones = np.zeros(M, dtype=np.float32)
        metrics: dict[str, np.ndarray] = {}
        for m, env in enumerate(self.envs):
            if offers is None:
                o, r, d, info = env.step(actions[m])
            else:
                o, r, d, info = env.step(actions[m], offers[m])
            rewards[m] = r
            dones[m] = float(d)
            for k, v in info.items():
                if k not in metrics:
                    metrics[k] = np.zeros(M, dtype=np.float32)
                metrics[k][m] = v
            if d:
                o = env.reset()
            obs[m] = o
        self.last_obs = obs
        return obs, rewards, dones, metrics

    def get_global_state(self) -> np.ndarray:
        g = np.zeros((self.n_envs, self.global_dim), dtype=np.float32)
        for m, env in enumerate(self.envs):
            g[m] = env.get_global_state()
        return g
