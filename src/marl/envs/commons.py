"""Çok ajanlı commons (ortak kaynak) hayatta kalma ortamı (Faz 2).

Faz 1'den farkı: yiyecek artık paylaşılan, TÜKENEBİLİR bir kaynak. Kalan
stoğa göre lojistik yenilenir (az kalırsa yavaşlar, biterse geri gelmez).
Aşırı toplama -> çöküş (tragedy of the commons). İletişim YOK; bu kasıtlı,
amaç işbirliği/çöküş temel çizgisini görmek.

Ölüm yerine "açlık" modeli: enerji 0'a inince ajan oyunda kalır ama her
adım ceza alır. Bölümler sabit uzunlukta -> ölü-ajan maskeleme derdi yok,
sürdürülebilirlik temiz ölçülür.

API:  reset() -> obs(N, obs_dim);  step(actions[N]) -> (obs, rewards[N], done, info)
      get_global_state() -> küresel durum (merkezî kritik için).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# eylem -> (satır, sütun): 0=yukarı 1=aşağı 2=sol 3=sağ 4=bekle
_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0),
}


@dataclass
class CommonsConfig:
    grid_size: int = 10
    view_radius: int = 2
    n_agents: int = 2
    capacity: int = 25            # ızgaradaki max yiyecek (kaynak tavanı)
    start_food: int = 25          # başlangıçta dolu
    regen_rate: float = 0.15      # lojistik büyüme oranı
    max_energy: float = 30.0
    start_energy: float = 20.0
    metabolism: float = 1.0
    food_energy: float = 8.0
    max_steps: int = 200
    reward_eat: float = 1.0       # toplama teşviki (açgözlülük dürtüsü)
    reward_alive: float = 0.05    # enerji > 0 iken
    reward_starve: float = -0.5   # enerji == 0 iken (çöküşün bireysel bedeli)


class CommonsEnv:
    """N ajan, tek ızgara, paylaşılan tükenebilir yiyecek kaynağı."""

    def __init__(self, config: CommonsConfig | None = None, seed: int | None = None) -> None:
        self.cfg = config or CommonsConfig()
        self.rng = np.random.default_rng(seed)
        self.n_agents = self.cfg.n_agents
        self.action_dim = 5
        rad = self.cfg.view_radius
        patch = (2 * rad + 1) ** 2
        self.obs_dim = 2 * patch + 1                       # yiyecek + diğer ajanlar + enerji
        n = self.cfg.grid_size
        self.global_dim = self.n_agents * 3 + n * n + 1    # ajan(poz2+enerji1) + yiyecek haritası + stok

        self._agents: list[tuple[int, int]] = []
        self._energy: np.ndarray = np.zeros(self.n_agents, dtype=np.float32)
        self._food: set[tuple[int, int]] = set()
        self._regen_acc: float = 0.0                       # kesirli büyüme biriktirici
        self._steps: int = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.cfg.grid_size
        self._agents = [
            (int(self.rng.integers(n)), int(self.rng.integers(n))) for _ in range(self.n_agents)
        ]
        self._energy = np.full(self.n_agents, self.cfg.start_energy, dtype=np.float32)
        self._food = set()
        self._spawn_food(self.cfg.start_food)
        self._regen_acc = 0.0
        self._steps = 0
        return self._get_obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        n = self.cfg.grid_size
        rewards = np.zeros(self.n_agents, dtype=np.float32)

        # ajanları rastgele sırada işle (aynı yiyeceğe çakışmada adalet)
        order = np.arange(self.n_agents)
        self.rng.shuffle(order)
        for i in order:
            dr, dc = _DELTAS[int(actions[i])]
            r, c = self._agents[i]
            self._agents[i] = (min(max(r + dr, 0), n - 1), min(max(c + dc, 0), n - 1))
            self._energy[i] -= self.cfg.metabolism
            if self._agents[i] in self._food:
                self._food.discard(self._agents[i])      # kaynaktan düşülür (tükenir)
                self._energy[i] = min(self._energy[i] + self.cfg.food_energy, self.cfg.max_energy)
                rewards[i] += self.cfg.reward_eat

        # açlık / sağ kalım ödülü
        for i in range(self.n_agents):
            if self._energy[i] <= 0.0:
                self._energy[i] = 0.0
                rewards[i] += self.cfg.reward_starve
            else:
                rewards[i] += self.cfg.reward_alive

        self._regenerate()
        self._steps += 1
        done = self._steps >= self.cfg.max_steps
        info = {
            "stock": len(self._food),
            "mean_energy": float(self._energy.mean()),
            "starving": int((self._energy <= 0.0).sum()),
        }
        return self._get_obs(), rewards, done, info

    def _regenerate(self) -> None:
        """Lojistik büyüme. Stok 0 -> büyüme 0 -> kalıcı çöküş."""
        stock = len(self._food)
        growth = self.cfg.regen_rate * stock * (1.0 - stock / self.cfg.capacity)
        if growth <= 0.0:
            return
        self._regen_acc += growth
        add = int(self._regen_acc)
        if add > 0:
            self._spawn_food(add)
            self._regen_acc -= add

    def _spawn_food(self, count: int) -> None:
        n = self.cfg.grid_size
        attempts = 0
        while count > 0 and len(self._food) < self.cfg.capacity and attempts < 10 * self.cfg.capacity:
            cell = (int(self.rng.integers(n)), int(self.rng.integers(n)))
            attempts += 1
            if cell not in self._food:
                self._food.add(cell)
                count -= 1

    def _get_obs(self) -> np.ndarray:
        """Her ajan için egosentrik: yiyecek haritası + diğer ajanlar + enerji."""
        rad = self.cfg.view_radius
        size = 2 * rad + 1
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.n_agents):
            r0, c0 = self._agents[i]
            food_patch = np.zeros((size, size), dtype=np.float32)
            other_patch = np.zeros((size, size), dtype=np.float32)
            for dr in range(-rad, rad + 1):
                for dc in range(-rad, rad + 1):
                    cell = (r0 + dr, c0 + dc)
                    if cell in self._food:
                        food_patch[dr + rad, dc + rad] = 1.0
                    for j in range(self.n_agents):
                        if j != i and self._agents[j] == cell:
                            other_patch[dr + rad, dc + rad] = 1.0
                            break
            energy_norm = np.float32(self._energy[i] / self.cfg.max_energy)
            obs[i] = np.concatenate([food_patch.ravel(), other_patch.ravel(), [energy_norm]])
        return obs

    def get_global_state(self) -> np.ndarray:
        """Merkezî kritik girişi: tüm ajan poz+enerji + tam yiyecek haritası + stok."""
        n = self.cfg.grid_size
        parts: list[float] = []
        for i in range(self.n_agents):
            r, c = self._agents[i]
            parts.extend([r / (n - 1), c / (n - 1), float(self._energy[i] / self.cfg.max_energy)])
        food_map = np.zeros(n * n, dtype=np.float32)
        for (r, c) in self._food:
            food_map[r * n + c] = 1.0
        stock_norm = len(self._food) / self.cfg.capacity
        return np.concatenate([np.array(parts, dtype=np.float32), food_map, [stock_norm]]).astype(np.float32)
