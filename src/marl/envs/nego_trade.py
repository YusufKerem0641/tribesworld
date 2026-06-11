"""NegotiationTradeEnv: çok turlu (alternating-offer) müzakere + partner hafızası.

TradeWorldEnv'in alt sınıfı — hareket/toplama/metabolizma/sağkalım aynen
miras; YALNIZ takas çözümü override edilir. Takas miktarı tek atış değil;
bitişik tamamlayıcı çiftler TUR TUR pazarlık eder:
  teklif = 0      -> "el sıkış / kabul" (iki tarafın açık teklifi varsa anlaş)
  teklif = 1..K   -> "şu kadar veririm" (yeni teklif / karşı teklif)
Ret = kabul etmeyip yeni teklif vermek. Tur limiti aşılırsa masa dağılır.

HAFIZA (reputation): her ajan i, her partner j için EMA bir itibar skoru tutar
= "j bana geçmişte ortalama ne kadar verdi". i'nin gözlemine girer -> cimri
partneri cezalama / cömerde cömertlik (reciprocity) ÖĞRENİLEBİLİR.

Reputation'ın işe yaraması için TEKRAR KARŞILAŞMA gerekir -> grid küçük tutulur.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import manhattan
from .trade import TradeConfig, TradeWorldEnv


@dataclass
class NegoConfig(TradeConfig):
    grid_size: int = 6            # küçük: tekrar karşılaşma -> reputation anlamlı
    n_agents: int = 4
    n_resources: int = 2
    n_resource_cells: int = 12
    max_rounds: int = 5           # bir pazarlık masasının tur limiti
    rep_alpha: float = 0.2        # itibar EMA güncelleme oranı
    max_offer: int = 6            # en yüksek teklif (offer_levels = max_offer+1)


class NegotiationTradeEnv(TradeWorldEnv):
    def __init__(self, config: NegoConfig | None = None, seed: int | None = None) -> None:
        super().__init__(config or NegoConfig(), seed=seed)
        # PAZARLIK(4) gözlem eki: partner_teklifi, partner_itibari, kendi_teklifim, tur_yasi
        self.obs_dim += 4
        # küresel ek: tüm açık teklifler
        self.global_dim += self.n_agents

        N = self.n_agents
        self._open_offer = np.zeros(N, dtype=np.float32)   # i'nin açık (bekleyen) teklifi
        self._partner = np.full(N, -1, dtype=np.int64)     # i'nin mevcut pazarlık partneri
        self._nego_age = np.zeros(N, dtype=np.int64)       # masanın yaşı (tur)
        self._reputation = np.zeros((N, N), dtype=np.float32)  # rep[i,j]=j'nin i'ye cömertliği (EMA)
        self._partner_now: np.ndarray | None = None        # bu adımın eşleşmesi (obs için cache)

    def reset(self, seed: int | None = None) -> np.ndarray:
        self._open_offer[:] = 0.0
        self._partner[:] = -1
        self._nego_age[:] = 0
        self._reputation[:] = 0.0
        self._partner_now = None
        return super().reset(seed)

    # ---- takas çözümü: anlık takas yerine çok turlu müzakere ----

    def _resolve_trades(self, rewards: np.ndarray, offers: np.ndarray | None) -> tuple[int, float]:
        N = self.n_agents
        if offers is None:
            offers = np.zeros(N, dtype=np.int64)   # teklif yok -> bu adımda masa ilerlemez

        partner = self._match_partners()
        self._partner_now = partner                # aynı adımda _get_obs yeniden hesaplamasın

        # 1) ÖNCE kabul/anlaşmaları çöz (önceki turdan kalan açık tekliflerle)
        n_trades = 0
        volume = 0.0
        traded = np.zeros(N, dtype=bool)
        for i in range(N):
            j = int(partner[i])
            if j < 0 or j <= i or traded[i] or traded[j]:
                continue
            # anlaşma: en az biri "kabul" (0) dedi VE iki tarafın da açık teklifi var
            accept = (offers[i] == 0) or (offers[j] == 0)
            if accept and self._open_offer[i] > 0 and self._open_offer[j] > 0:
                si, sj = int(self.specialty[i]), int(self.specialty[j])
                give_i = float(min(self._open_offer[i], self._inv[i, si]))
                give_j = float(min(self._open_offer[j], self._inv[j, sj]))
                if give_i > 0 and give_j > 0:
                    self._inv[i, si] -= give_i
                    self._inv[j, si] += give_i
                    self._inv[j, sj] -= give_j
                    self._inv[i, sj] += give_j
                    rewards[i] += self.cfg.reward_trade * give_j   # aldığın kadar
                    rewards[j] += self.cfg.reward_trade * give_i
                    # itibar güncelle: karşının VERDİĞİ miktar (EMA)
                    a = self.cfg.rep_alpha
                    self._reputation[i, j] = (1 - a) * self._reputation[i, j] + a * give_j
                    self._reputation[j, i] = (1 - a) * self._reputation[j, i] + a * give_i
                    traded[i] = traded[j] = True
                    n_trades += 1
                    volume += give_i + give_j
                    self._reset_table(i)
                    self._reset_table(j)
        np.clip(self._inv, 0.0, self.cfg.max_inventory, out=self._inv)

        # 2) SONRA yeni teklifleri (PROPOSE) güncelle (takas olmayanlar için)
        for i in range(N):
            if traded[i]:
                continue
            j = int(partner[i])
            if j < 0:
                self._reset_table(i)               # partner yok -> masa dağıl
                continue
            if int(self._partner[i]) != j:         # yeni partner -> taze masa
                self._open_offer[i] = 0.0
                self._nego_age[i] = 0
                self._partner[i] = j
            if offers[i] >= 1:                      # PROPOSE
                self._open_offer[i] = float(offers[i])
            self._nego_age[i] += 1
            if self._nego_age[i] > self.cfg.max_rounds:
                self._reset_table(i)               # masa zaman aşımı

        return n_trades, volume

    def _match_partners(self) -> np.ndarray:
        """Her ajan için ilk bitişik (Manhattan<=1) tamamlayıcı-uzmanlık partneri."""
        N = self.n_agents
        partner = np.full(N, -1, dtype=np.int64)
        for i in range(N):
            for j in range(N):
                if j == i or self.specialty[j] == self.specialty[i]:
                    continue
                if manhattan(self._agents[i], self._agents[j]) <= 1:
                    partner[i] = j
                    break
        return partner

    def _reset_table(self, i: int) -> None:
        self._open_offer[i] = 0.0
        self._nego_age[i] = 0
        self._partner[i] = -1

    # ---- gözlem / küresel durum: temel + pazarlık eki ----

    def _agent_obs(self, i: int) -> np.ndarray:
        if self._partner_now is None:              # reset yolu: bu adım için hesapla
            self._partner_now = self._match_partners()
        j = int(self._partner_now[i])
        moff = float(self.cfg.max_offer)
        if j >= 0:
            nego = np.array([
                self._open_offer[j] / moff,            # partnerin açık teklifi
                self._reputation[i, j] / moff,         # partnerin bana itibarı (geçmiş cömertlik)
                self._open_offer[i] / moff,            # kendi açık teklifim
                self._nego_age[i] / float(self.cfg.max_rounds),
            ], dtype=np.float32)
        else:
            nego = np.zeros(4, dtype=np.float32)
        return np.concatenate([super()._agent_obs(i), nego])

    def _get_obs(self) -> np.ndarray:
        obs = super()._get_obs()
        self._partner_now = None                   # cache yalnız bu adım için geçerli
        return obs

    def get_global_state(self) -> np.ndarray:
        parts = self._global_parts()
        parts.extend((self._open_offer / float(self.cfg.max_offer)).tolist())
        return np.array(parts, dtype=np.float32)
