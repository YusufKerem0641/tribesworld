"""TribesWorld: iki kabilenin bölgesel kaynak rekabeti.

Düzen (sütun şeritleri):  [ ev-0 | merkez | ev-1 ]
  - Her kabilenin EVİNDEKİ kaynak kıt: tek başına 4 ajanı BESLEYEMEZ
    (lojistik yenilenmenin tavanı metabolizmanın altında).
  - MERKEZ zengin ama paylaşılan -> iki kabile orada karşılaşır.
  - Kaynak lojistik yenilenir: aşırı toplama -> KALICI çöküş.

Ödül karışımı (kabile baskısının kaynağı):
  r_i = alpha * bireysel_i + (1 - alpha) * kabile_ortalaması
  alpha=1 tam bencil, alpha=0 tam takım. Kabile-içi işbirliği + kabileler
  arası rekabet gerilimi buradan doğar.

API: reset() -> obs(N,obs_dim); step(actions[N]) -> (obs, rewards[N], done, info)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import DELTAS, N_MOVE_ACTIONS, manhattan, move, patch_from_cells

HOME0, CENTER, HOME1 = 0, 1, 2   # bölge indeksleri


@dataclass
class TribesConfig:
    grid_size: int = 12
    zone_width: int = 4           # ev şeridi genişliği (merkez = kalan orta şerit)
    view_radius: int = 2
    n_per_team: int = 4           # kabile başına ajan (toplam 2x)
    home_capacity: int = 8        # ev bölgesi kaynak tavanı (kıt)
    center_capacity: int = 16     # merkez tavanı (zengin)
    regen_rate: float = 0.25      # lojistik büyüme oranı (0.15 fazla sıkıydı: max yenilenme
                                  # 1.2/adım vs 8 ajanın 1.0 ihtiyacı -> öğrenme boğuluyordu)
    max_energy: float = 30.0
    start_energy: float = 20.0
    metabolism: float = 1.0
    food_energy: float = 8.0
    max_steps: int = 200
    reward_eat: float = 1.0
    reward_alive: float = 0.05
    reward_starve: float = -0.5
    alpha: float = 0.5            # ödül karışımı: bireysel pay (1=bencil, 0=tam takım)
    # inşa: yönlü duvar koyma. Duvar TAKIM-GEÇİRGENDİR (kendi takımın
    # geçer, düşman geçemez — kapı mantığı) -> saf savunma aracı, öğrenilebilir.
    enable_build: bool = True
    wall_cost: float = 2.0        # duvar başına enerji bedeli (spam freni)
    wall_lifetime: int = 80       # duvar bu kadar adım sonra çürür


class TribesWorldEnv:
    def __init__(self, config: TribesConfig | None = None, seed: int | None = None) -> None:
        self.cfg = config or TribesConfig()
        self.rng = np.random.default_rng(seed)
        self.n_agents = 2 * self.cfg.n_per_team
        self.teams = np.array([0] * self.cfg.n_per_team + [1] * self.cfg.n_per_team, dtype=np.int64)
        # eylemler: 5 hareket + (inşa açıksa) 4 yönlü duvar koyma
        self.action_dim = N_MOVE_ACTIONS + (4 if self.cfg.enable_build else 0)
        rad = self.cfg.view_radius
        patch = (2 * rad + 1) ** 2
        # gözlem: yiyecek + takım arkadaşları + düşmanlar + kendi-duvar + düşman-duvar
        # (5 pencere) + enerji(1) + kendi konumu(2) + takım one-hot(2).
        # Duvar pencereleri enable_build=False'ta hep sıfır -> ablasyon aynı girdi yapısıyla adil.
        self.obs_dim = 5 * patch + 5
        n = self.cfg.grid_size
        # küresel: ajan başına poz(2)+enerji(1)+takım(1) + yiyecek + 2 takım duvar haritası
        self.global_dim = 4 * self.n_agents + 3 * n * n

        self._zone_caps = [self.cfg.home_capacity, self.cfg.center_capacity, self.cfg.home_capacity]
        self._agents: list[tuple[int, int]] = []
        self._energy = np.zeros(self.n_agents, dtype=np.float32)
        self._food: dict[int, set[tuple[int, int]]] = {z: set() for z in (HOME0, CENTER, HOME1)}
        self._occupied: set[tuple[int, int]] = set()      # tüm yiyecek hücreleri (artımlı)
        self._walls: dict[tuple[int, int], tuple[int, int]] = {}   # hücre -> (takım, çürüme adımı)
        self._regen_acc = [0.0, 0.0, 0.0]                 # bölge başına kesirli büyüme
        self._steps = 0

    def _zone_of(self, col: int) -> int:
        if col < self.cfg.zone_width:
            return HOME0
        if col >= self.cfg.grid_size - self.cfg.zone_width:
            return HOME1
        return CENTER

    def _zone_cols(self, zone: int) -> tuple[int, int]:
        """Bölgenin sütun aralığı [lo, hi)."""
        n, zw = self.cfg.grid_size, self.cfg.zone_width
        if zone == HOME0:
            return 0, zw
        if zone == HOME1:
            return n - zw, n
        return zw, n - zw

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        n = self.cfg.grid_size
        # her kabile kendi evinde doğar
        self._agents = []
        for i in range(self.n_agents):
            zone = HOME0 if self.teams[i] == 0 else HOME1
            lo, hi = self._zone_cols(zone)
            self._agents.append((int(self.rng.integers(n)), int(self.rng.integers(lo, hi))))
        self._energy = np.full(self.n_agents, self.cfg.start_energy, dtype=np.float32)
        self._food = {z: set() for z in (HOME0, CENTER, HOME1)}
        self._occupied = set()
        self._walls = {}
        for z in (HOME0, CENTER, HOME1):
            self._spawn_food(z, self._zone_caps[z])       # bölgeler dolu başlar
        self._regen_acc = [0.0, 0.0, 0.0]
        self._steps = 0
        return self._get_obs()

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        n = self.cfg.grid_size
        N = self.n_agents
        r_ind = np.zeros(N, dtype=np.float32)             # bireysel ödüller (karışımdan önce)

        # 0. çürüyen duvarları kaldır
        if self._walls:
            self._walls = {c: tw for c, tw in self._walls.items() if tw[1] > self._steps}

        # 1. hareket (+ duvar engeli) + 2. yeme (yenisi GELMEZ — regen halleder)
        for i in range(N):
            a = int(actions[i])
            if a < N_MOVE_ACTIONS:
                target = move(self._agents[i], a, n)
                w = self._walls.get(target)
                if w is None or w[0] == int(self.teams[i]):   # kendi duvarın kapıdır
                    self._agents[i] = target
            cell = self._agents[i]
            if cell in self._occupied:
                z = self._zone_of(cell[1])
                self._food[z].discard(cell)
                self._occupied.discard(cell)
                self._energy[i] = min(self._energy[i] + self.cfg.food_energy, self.cfg.max_energy)
                r_ind[i] += self.cfg.reward_eat

        # 2b. inşa/yıkma: aynı yönlü eylem çift işlevli (rastgele sırada — adalet).
        # Hedef boşsa duvar KURAR; hedefte DÜŞMAN duvarı varsa YIKAR (aynı bedel).
        # Yıkma olmadan duvarlar karşılıklı sabotaj silahına dönüşüyordu (kirlilik dengesi).
        if self.cfg.enable_build:
            for i in self.rng.permutation(N):
                a = int(actions[i])
                if a < N_MOVE_ACTIONS:
                    continue
                dr, dc = DELTAS[a - N_MOVE_ACTIONS]        # 0..3 -> hareketle aynı yön sırası
                r0, c0 = self._agents[i]
                cell = (r0 + dr, c0 + dc)
                if not (0 <= cell[0] < n and 0 <= cell[1] < n):
                    continue                               # ızgara dışı hedef yok
                if self._energy[i] <= self.cfg.wall_cost:
                    continue                               # bedeli ödeyemiyorsan yok
                existing = self._walls.get(cell)
                if existing is not None:
                    if existing[0] != int(self.teams[i]):  # düşman duvarı -> yık
                        del self._walls[cell]
                        self._energy[i] -= self.cfg.wall_cost
                    continue                               # kendi duvarın -> dokunma
                if cell in self._occupied:
                    continue                               # yiyecek hücresine duvar yok
                if any(self._agents[j] == cell for j in range(N)):
                    continue                               # üstünde ajan varken yok
                self._energy[i] -= self.cfg.wall_cost
                self._walls[cell] = (int(self.teams[i]), self._steps + self.cfg.wall_lifetime)

        # 3. metabolizma + sağ kalım
        self._energy -= self.cfg.metabolism
        for i in range(N):
            if self._energy[i] <= 0.0:
                self._energy[i] = 0.0
                r_ind[i] += self.cfg.reward_starve
            else:
                r_ind[i] += self.cfg.reward_alive

        # 4. bölge başına lojistik yenilenme (stok 0 -> büyüme 0 -> kalıcı çöküş)
        for z in (HOME0, CENTER, HOME1):
            stock = len(self._food[z])
            growth = self.cfg.regen_rate * stock * (1.0 - stock / self._zone_caps[z])
            if growth > 0.0:
                self._regen_acc[z] += growth
                add = int(self._regen_acc[z])
                if add > 0:
                    self._spawn_food(z, add)
                    self._regen_acc[z] -= add

        # 5. ödül karışımı: r = alpha*bireysel + (1-alpha)*kabile ortalaması
        a = self.cfg.alpha
        rewards = np.empty(N, dtype=np.float32)
        for t in (0, 1):
            mask = self.teams == t
            rewards[mask] = a * r_ind[mask] + (1.0 - a) * float(r_ind[mask].mean())

        # 6. metrikler: bölge stokları, kabile başına açlık, düşman teması
        contacts = 0
        for i in range(N):
            for j in range(i + 1, N):
                if self.teams[i] != self.teams[j] and manhattan(self._agents[i], self._agents[j]) <= 1:
                    contacts += 1
        starv0 = int((self._energy[self.teams == 0] <= 0.0).sum())
        starv1 = int((self._energy[self.teams == 1] <= 0.0).sum())

        # istihkâm imzası: ev sınırı sütunlarındaki duvarlar (kale davranışı ölçüsü)
        zw = self.cfg.zone_width
        border_cols = {zw - 1, zw, n - zw - 1, n - zw}
        walls_border = sum(1 for (_, c) in self._walls if c in border_cols)

        self._steps += 1
        done = self._steps >= self.cfg.max_steps
        info = {
            "stok_c": float(len(self._food[CENTER])),
            "stok_ev": (len(self._food[HOME0]) + len(self._food[HOME1])) / 2.0,
            "starv0": float(starv0),
            "starv1": float(starv1),
            "temas": float(contacts),
            "duvar": float(len(self._walls)),
            "duvar_sinir": float(walls_border),
        }
        return self._get_obs(), rewards, done, info

    def _spawn_food(self, zone: int, count: int) -> None:
        n = self.cfg.grid_size
        lo, hi = self._zone_cols(zone)
        attempts = 0
        while count > 0 and len(self._food[zone]) < self._zone_caps[zone] and attempts < 50 * (count + 1):
            cell = (int(self.rng.integers(n)), int(self.rng.integers(lo, hi)))
            attempts += 1
            if cell not in self._occupied and cell not in self._walls:
                self._food[zone].add(cell)
                self._occupied.add(cell)
                count -= 1

    def _get_obs(self) -> np.ndarray:
        rad = self.cfg.view_radius
        n = self.cfg.grid_size
        # takım başına duvar kümeleri (ajan döngüsünden önce bir kez)
        walls_of = ({c for c, (t, _) in self._walls.items() if t == 0},
                    {c for c, (t, _) in self._walls.items() if t == 1})
        obs = np.zeros((self.n_agents, self.obs_dim), dtype=np.float32)
        for i in range(self.n_agents):
            pos = self._agents[i]
            team = int(self.teams[i])
            mates = {p for j, p in enumerate(self._agents) if j != i and self.teams[j] == self.teams[i]}
            foes = {p for j, p in enumerate(self._agents) if self.teams[j] != self.teams[i]}
            food_p = patch_from_cells(pos, rad, self._occupied)
            mate_p = patch_from_cells(pos, rad, mates)
            foe_p = patch_from_cells(pos, rad, foes)
            wall_own_p = patch_from_cells(pos, rad, walls_of[team])
            wall_foe_p = patch_from_cells(pos, rad, walls_of[1 - team])
            team_oh = [1.0, 0.0] if team == 0 else [0.0, 1.0]
            extras = np.array([
                self._energy[i] / self.cfg.max_energy,
                pos[0] / (n - 1), pos[1] / (n - 1),
                *team_oh,
            ], dtype=np.float32)
            obs[i] = np.concatenate([
                food_p.ravel(), mate_p.ravel(), foe_p.ravel(),
                wall_own_p.ravel(), wall_foe_p.ravel(), extras,
            ])
        return obs

    def get_global_state(self) -> np.ndarray:
        n = self.cfg.grid_size
        parts: list[float] = []
        for i in range(self.n_agents):
            r, c = self._agents[i]
            parts.extend([
                r / (n - 1), c / (n - 1),
                float(self._energy[i] / self.cfg.max_energy),
                float(self.teams[i]),
            ])
        food_map = np.zeros(n * n, dtype=np.float32)
        for (r, c) in self._occupied:
            food_map[r * n + c] = 1.0
        wall_maps = np.zeros((2, n * n), dtype=np.float32)
        for (r, c), (t, _) in self._walls.items():
            wall_maps[t, r * n + c] = 1.0
        return np.concatenate(
            [np.array(parts, dtype=np.float32), food_map, wall_maps[0], wall_maps[1]]
        ).astype(np.float32)
