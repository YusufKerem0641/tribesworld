"""TradeWorld: takas-tabanlı, çok kaynaklı çok ajanlı hayatta kalma ortamı.

R kaynak tipi. Ajanlar uzmanlaşmış — her biri YALNIZ bir kaynağı toplayabilir,
ama HEPSİNE muhtaç (metabolizma tümünü tüketir). Hayatta kalmak için TAKAS şart.

Uzmanlık ve envanter GİZLİ; başkalarının yalnız KONUMUNU görürler -> kimin neye
sahip/muhtaç olduğunu ancak SİNYALDEN çıkarabilirler (mesaj kanalı, trainer'da).

  R=2: su/yiyecek (Faz 3-trade). Görüş + 2 tip -> ortak ucuza bulunur, dil çıkmaz.
  R=4: BİLGİ DARBOĞAZI (Faz 3c). Rastgele ortak ~1/R isabet, ihtiyaç dinamik ve
       gizli -> doğru ortağı sinyalsiz bulmak pahalı -> sinyal değerli.

step() ortak iskeleti hook'lara bölünmüştür (hareket/toplama/metabolizma/takas/
sağkalım); NegotiationTradeEnv yalnız takas çözümünü override eder.

API: reset() -> obs(N,obs_dim); step(actions[N], offers=None) -> (obs, rew, done, info)
     offers[N] verilirse takas miktarı AJAN KARARIDIR (bkz. _resolve_trades).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import N_MOVE_ACTIONS, manhattan, move, patch_from_cells


@dataclass
class TradeConfig:
    grid_size: int = 8
    view_radius: int = 2
    n_agents: int = 8             # uzmanlıklar i % n_resources ile dağıtılır
    n_resources: int = 4
    n_resource_cells: int = 24    # tipler arası eşit dağıtılır
    max_inventory: float = 30.0
    start_inventory: float = 12.0
    metabolism: float = 0.25      # her adım TÜM kaynaklardan düşülür
    harvest_amount: float = 8.0   # kendi kaynağını toplamak kolay
    trade_amount: float = 4.0     # offers verilmezse sabit takas miktarı
    max_steps: int = 200
    reward_alive: float = 0.05    # tüm kaynaklar > 0 iken
    reward_starve: float = -0.4   # herhangi biri 0 iken
    reward_trade: float = 0.1     # ALINAN birim başına takas ödülü


class TradeWorldEnv:
    def __init__(self, config: TradeConfig | None = None, seed: int | None = None) -> None:
        self.cfg = config or TradeConfig()
        self.rng = np.random.default_rng(seed)
        self.n_agents = self.cfg.n_agents
        self.R = self.cfg.n_resources
        self.action_dim = N_MOVE_ACTIONS
        rad = self.cfg.view_radius
        patch = (2 * rad + 1) ** 2
        # gözlem: uzmanlık(R) + envanter(R) + kendi-kaynak haritası(patch) + diğer ajanlar(patch)
        self.obs_dim = 2 * self.R + 2 * patch
        # küresel: ajan başına poz(2) + uzmanlık one-hot(R) + envanter(R)
        self.global_dim = self.n_agents * (2 + 2 * self.R)
        self.specialty = np.array([i % self.R for i in range(self.n_agents)], dtype=np.int64)
        # tüm farklı-ajan çiftleri sabittir; her adım yeniden kurulmaz
        self._pairs = [(i, j) for i in range(self.n_agents) for j in range(i + 1, self.n_agents)]

        self._agents: list[tuple[int, int]] = []
        self._inv = np.zeros((self.n_agents, self.R), dtype=np.float32)
        self._res: dict[int, set[tuple[int, int]]] = {r: set() for r in range(self.R)}
        self._occupied: set[tuple[int, int]] = set()   # tüm kaynak hücreleri (artımlı)
        self._steps = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.cfg.grid_size
        self._agents = [(int(self.rng.integers(n)), int(self.rng.integers(n))) for _ in range(self.n_agents)]
        self._inv = np.full((self.n_agents, self.R), self.cfg.start_inventory, dtype=np.float32)
        self._res = {r: set() for r in range(self.R)}
        self._occupied = set()
        per_type = self.cfg.n_resource_cells // self.R
        for r in range(self.R):
            self._spawn_resource(r, per_type)
        self._steps = 0
        return self._get_obs()

    def step(
        self, actions: np.ndarray, offers: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        rewards = np.zeros(self.n_agents, dtype=np.float32)
        self._move_agents(actions)
        self._harvest()
        self._apply_metabolism()
        n_trades, volume = self._resolve_trades(rewards, offers)
        self._survival_rewards(rewards)

        self._steps += 1
        done = self._steps >= self.cfg.max_steps
        starving = int((self._inv <= 0.0).any(axis=1).sum())
        info = {"trades": float(n_trades), "volume": float(volume), "starving": float(starving)}
        return self._get_obs(), rewards, done, info

    # ---- step alt-aşamaları (hook'lar) ----

    def _move_agents(self, actions: np.ndarray) -> None:
        n = self.cfg.grid_size
        for i in range(self.n_agents):
            self._agents[i] = move(self._agents[i], int(actions[i]), n)

    def _harvest(self) -> None:
        """Kendi uzmanlık kaynağının hücresine basan toplar; yerine yenisi doğar."""
        for i in range(self.n_agents):
            sp = int(self.specialty[i])
            if self._agents[i] in self._res[sp]:
                self._res[sp].discard(self._agents[i])
                self._occupied.discard(self._agents[i])
                self._inv[i, sp] = min(self._inv[i, sp] + self.cfg.harvest_amount, self.cfg.max_inventory)
                self._spawn_resource(sp, 1)

    def _apply_metabolism(self) -> None:
        self._inv -= self.cfg.metabolism
        np.clip(self._inv, 0.0, self.cfg.max_inventory, out=self._inv)

    def _resolve_trades(self, rewards: np.ndarray, offers: np.ndarray | None) -> tuple[int, float]:
        """Anlık takas: bitişik, farklı uzmanlık çiftleri uzmanlıklarını değişir.
        offers[i] = ajanın vermeye razı olduğu birim (None -> sabit trade_amount).
        Her ajan adımda en çok 1 takas yapar. (n_trades, volume) döndürür."""
        n_trades = 0
        volume = 0.0
        traded = np.zeros(self.n_agents, dtype=bool)
        for idx in self.rng.permutation(len(self._pairs)):
            i, j = self._pairs[idx]
            si, sj = int(self.specialty[i]), int(self.specialty[j])
            if traded[i] or traded[j] or si == sj:
                continue
            if manhattan(self._agents[i], self._agents[j]) > 1:
                continue
            if offers is None:
                give_i = give_j = self.cfg.trade_amount
            else:
                # her ajan kendi teklifi kadar verir (kendi uzmanlık envanteriyle sınırlı)
                give_i = float(min(offers[i], self._inv[i, si]))
                give_j = float(min(offers[j], self._inv[j, sj]))
            if offers is None and (self._inv[i, si] < give_i or self._inv[j, sj] < give_j):
                continue                          # sabit modda iki tarafın da fazlası olmalı
            if give_i <= 0.0 and give_j <= 0.0:
                continue                          # iki taraf da vermiyor -> takas yok
            self._inv[i, si] -= give_i
            self._inv[j, si] += give_i            # i, uzmanlığını (si) j'ye verir
            self._inv[j, sj] -= give_j
            self._inv[i, sj] += give_j            # j, uzmanlığını (sj) i'ye verir
            # ödül: her ajan ALDIĞI miktarla orantılı (karşılıklılık teşviki)
            rewards[i] += self.cfg.reward_trade * give_j
            rewards[j] += self.cfg.reward_trade * give_i
            traded[i] = traded[j] = True
            n_trades += 1
            volume += give_i + give_j
        np.clip(self._inv, 0.0, self.cfg.max_inventory, out=self._inv)
        return n_trades, volume

    def _survival_rewards(self, rewards: np.ndarray) -> None:
        for i in range(self.n_agents):
            if np.all(self._inv[i] > 0.0):
                rewards[i] += self.cfg.reward_alive
            else:
                rewards[i] += self.cfg.reward_starve

    # ---- yardımcılar ----

    def _spawn_resource(self, rtype: int, count: int) -> None:
        n = self.cfg.grid_size
        attempts = 0
        while count > 0 and attempts < 50 * (count + 1):
            cell = (int(self.rng.integers(n)), int(self.rng.integers(n)))
            attempts += 1
            if cell not in self._occupied:
                self._res[rtype].add(cell)
                self._occupied.add(cell)
                count -= 1

    # ---- gözlem / küresel durum ----

    def _agent_obs(self, i: int) -> np.ndarray:
        """Ajanın temel gözlemi: uzmanlık + envanter + kendi-kaynak + diğer ajanlar.
        Alt sınıflar buna kendi eklerini concatenate eder."""
        rad = self.cfg.view_radius
        sp = int(self.specialty[i])
        own_map = patch_from_cells(self._agents[i], rad, self._res[sp])
        others = patch_from_cells(
            self._agents[i], rad, {p for k, p in enumerate(self._agents) if k != i}
        )
        spec_oh = np.zeros(self.R, dtype=np.float32)
        spec_oh[sp] = 1.0
        inv_n = self._inv[i] / self.cfg.max_inventory
        return np.concatenate([spec_oh, inv_n, own_map.ravel(), others.ravel()])

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.n_agents):
            obs[i] = self._agent_obs(i)
        return obs

    def _global_parts(self) -> list[float]:
        """Merkezî kritik girdisinin temel kısmı (poz + uzmanlık + envanter)."""
        n = self.cfg.grid_size
        parts: list[float] = []
        for i in range(self.n_agents):
            r, c = self._agents[i]
            spec_oh = [0.0] * self.R
            spec_oh[int(self.specialty[i])] = 1.0
            parts.extend([r / (n - 1), c / (n - 1)])
            parts.extend(spec_oh)
            parts.extend((self._inv[i] / self.cfg.max_inventory).tolist())
        return parts

    def get_global_state(self) -> np.ndarray:
        return np.array(self._global_parts(), dtype=np.float32)
