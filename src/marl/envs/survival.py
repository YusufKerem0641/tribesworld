"""Tek ajanlı hayatta kalma ızgara ortamı (Faz 1).

Ajan, enerjisi tükenmeden yiyecek toplayarak hayatta kalmayı öğrenir.
Gözlem egosentrik (ajan-merkezli) tutuldu; böylece Faz 2'de çok ajanlı
sürüme geçerken her ajan aynı gözlem mantığını paylaşabilir.

Gym benzeri sade API:  reset() -> obs,  step(action) -> (obs, reward, done, info)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SurvivalConfig:
    """Ortam parametreleri. Ödül ağırlıkları ayrı tutuldu çünkü ödül
    tasarımı işin sanat kısmı; ileride saf survival'a çekilebilir."""

    grid_size: int = 8
    view_radius: int = 2          # egosentrik pencere yarıçapı -> (2R+1)^2 hücre
    n_food: int = 5               # ızgarada aynı anda bulunan yiyecek sayısı
    max_energy: float = 100.0
    start_energy: float = 50.0
    metabolism: float = 1.0       # her adımda yakılan enerji
    food_energy: float = 25.0     # bir yiyeceğin verdiği enerji
    max_steps: int = 200
    reward_alive: float = 0.01    # her hayatta kalınan adım için
    reward_eat: float = 1.0       # yiyecek yeme ödülü
    reward_death: float = -1.0    # ölüm cezası


# eylem -> (satır, sütun) yer değişimi: 0=yukarı 1=aşağı 2=sol 3=sağ 4=bekle
_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0),
}


class SurvivalEnv:
    """Tek ajan, tek ızgara, enerji-tabanlı hayatta kalma."""

    def __init__(self, config: SurvivalConfig | None = None, seed: int | None = None) -> None:
        self.cfg = config or SurvivalConfig()
        self.rng = np.random.default_rng(seed)
        self.action_dim = 5
        r = self.cfg.view_radius
        self.obs_dim = (2 * r + 1) ** 2 + 1   # egosentrik yiyecek haritası + enerji

        # durum reset()'te kurulur
        self._agent: tuple[int, int] = (0, 0)
        self._energy: float = 0.0
        self._food: set[tuple[int, int]] = set()
        self._steps: int = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.cfg.grid_size
        self._agent = (int(self.rng.integers(n)), int(self.rng.integers(n)))
        self._energy = self.cfg.start_energy
        self._food = set()
        self._spawn_food(self.cfg.n_food)
        self._steps = 0
        return self._get_obs()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        n = self.cfg.grid_size
        dr, dc = _DELTAS[int(action)]
        r, c = self._agent
        # ızgara kenarında dur (taşma yok)
        self._agent = (min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1))

        self._energy -= self.cfg.metabolism
        reward = self.cfg.reward_alive
        ate = False
        if self._agent in self._food:
            self._food.discard(self._agent)
            self._energy = min(self._energy + self.cfg.food_energy, self.cfg.max_energy)
            reward += self.cfg.reward_eat
            ate = True
            self._spawn_food(1)   # tüketilen yiyeceğin yerine yenisi

        self._steps += 1
        done = False
        if self._energy <= 0.0:
            reward += self.cfg.reward_death
            done = True
        elif self._steps >= self.cfg.max_steps:
            done = True

        info = {"ate": ate, "energy": self._energy, "steps": self._steps}
        return self._get_obs(), reward, done, info

    def _spawn_food(self, count: int) -> None:
        """Boş hücrelere `count` adet yiyecek yerleştir."""
        n = self.cfg.grid_size
        while count > 0 and len(self._food) < n * n - 1:
            cell = (int(self.rng.integers(n)), int(self.rng.integers(n)))
            if cell != self._agent and cell not in self._food:
                self._food.add(cell)
                count -= 1

    def _get_obs(self) -> np.ndarray:
        """Egosentrik yiyecek haritası (ızgara dışı = 0) + normalize enerji."""
        r0, c0 = self._agent
        rad = self.cfg.view_radius
        size = 2 * rad + 1
        patch = np.zeros((size, size), dtype=np.float32)
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                if (r0 + dr, c0 + dc) in self._food:
                    patch[dr + rad, dc + rad] = 1.0
        energy_norm = np.float32(self._energy / self.cfg.max_energy)
        return np.concatenate([patch.ravel(), [energy_norm]]).astype(np.float32)
