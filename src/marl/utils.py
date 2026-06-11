"""Ortak yardımcılar: cihaz seçimi, seed, GAE, PPO clip kaybı, metrik/entropi."""
from __future__ import annotations

import random

import numpy as np
import torch


def resolve_device(name: str = "auto") -> str:
    """İstenen cihazı çöz ve yazdır.

    'auto'  -> CUDA varsa 'cuda', yoksa 'cpu'.
    'cuda'  -> CUDA yoksa uyarıp 'cpu'ya düş.
    'cpu'   -> 'cpu'.

    NOT: Küçük ağlar + adım adım rollout'ta GPU genelde CPU'dan yavaştır
    (tensör taşıma maliyeti hesaptan büyük). GPU ağlar/ortamlar ölçeklenince
    kazandırır.
    """
    name = name.lower()
    if name == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif name.startswith("cuda"):
        if torch.cuda.is_available():
            dev = name
        else:
            print("[uyarı] CUDA bulunamadı; CPU'ya düşülüyor.")
            dev = "cpu"
    else:
        dev = "cpu"

    if dev.startswith("cuda"):
        print(f"[cihaz] {dev} ({torch.cuda.get_device_name(0)})")
    else:
        print("[cihaz] cpu")
    return dev


def set_seed(seed: int) -> None:
    """Tüm RNG kaynaklarını sabitle (tüm eğitim girişleri bunu kullanır)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tail_mean(xs: list[float], k: int) -> float:
    """Son k elemanın ortalaması; boşsa nan (log tabloları için)."""
    tail = xs[-k:]
    return float(np.mean(tail)) if tail else float("nan")


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    nonterminal: np.ndarray,
    last_value: np.ndarray | float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized Advantage Estimation; (advantages, returns) döndürür.

    Zaman ekseni 0. boyut, gerisi serbest broadcast: tek env (T,), çok ajan
    (T,N) + nonterminal (T,1), vektörize (T,M,N) + nonterminal (T,M,1).
    done anında bölüm sınırını aşan bootstrap nonterminal ile maskelenir.
    """
    T = rewards.shape[0]
    adv = np.zeros_like(rewards)
    last_gae = np.zeros_like(values[0])
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * nonterminal[t] - values[t]
        last_gae = delta + gamma * gae_lambda * nonterminal[t] * last_gae
        adv[t] = last_gae
    return adv, adv + values


def ppo_clip_loss(
    new_logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor, clip_eps: float
) -> torch.Tensor:
    """PPO kırpılmış surrogate politika kaybı."""
    ratio = torch.exp(new_logp - old_logp)
    clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
    return -torch.min(ratio * advantages, clipped * advantages).mean()


def symbol_entropy(symbols: np.ndarray, vocab_size: int) -> float:
    """Sembol dağılımının entropisi (nats; maksimum ln(vocab_size)).
    Kanal çeşitli mi kullanılıyor sorusunun ölçüsü."""
    counts = np.bincount(symbols.reshape(-1), minlength=vocab_size).astype(np.float64)
    p = counts / counts.sum()
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum())
