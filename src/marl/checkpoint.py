"""Eğitilmiş model kaydet/yükle. Renderer ve devam-eğitimi için.

Checkpoint: ağ ağırlıkları + ortam meta verisi (boyutlar) -> renderer aynı
modeli sıfırdan kurup ağırlıkları yükleyebilir.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def save_checkpoint(path: str, model: nn.Module, env_meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "env_meta": env_meta}, path)
    print(f"[checkpoint] kaydedildi -> {path}")


def load_checkpoint(path: str, device: str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)
