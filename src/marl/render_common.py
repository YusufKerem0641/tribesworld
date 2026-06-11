"""Çok-ortam 2D izleyicilerin ortak iskeleti (panel ızgarası + frame/gif/live).

Her ortama özel renderer yalnız iki şey verir:
  draw_panel(ax, env)            -> tek ortamı çiz
  policy_step(model, env, dev)   -> tüm ortamlara eğitilmiş politikayla 1 adım
Kalan her şey (CLI, panel düzeni, animasyon/kayıt modları) burada.
"""
from __future__ import annotations

import argparse
import math
from typing import Callable

import numpy as np


def add_viewer_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--panels", type=int, default=16, help="aynı anda gösterilecek ortam sayısı")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--live", action="store_true", help="canlı pencere")
    parser.add_argument("--gif", type=str, default=None, help="GIF olarak kaydet")
    parser.add_argument("--frame", type=str, default=None, help="tek kare PNG kaydet (headless test)")
    parser.add_argument("--warmup", type=int, default=30, help="--frame öncesi atılacak adım")


def run_viewer(
    env,
    model,
    draw_panel: Callable,
    policy_step: Callable,
    args: argparse.Namespace,
    title: str,
) -> None:
    import matplotlib
    if not args.live:
        matplotlib.use("Agg")   # headless (GIF/PNG)
    import matplotlib.pyplot as plt

    cols = int(math.ceil(math.sqrt(args.panels)))
    rows = int(math.ceil(args.panels / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    axes = np.array(axes).reshape(-1)
    fig.suptitle(title, fontsize=11)

    def render_all() -> None:
        for k in range(args.panels):
            draw_panel(axes[k], env.envs[k])
        for k in range(args.panels, len(axes)):
            axes[k].axis("off")

    def update(_frame):
        policy_step(model, env, args.device)
        render_all()
        return axes

    if args.frame:
        for _ in range(args.warmup):
            policy_step(model, env, args.device)
        render_all()
        fig.tight_layout()
        fig.savefig(args.frame, dpi=90)
        print(f"[render] kare kaydedildi -> {args.frame}")
        return

    from matplotlib.animation import FuncAnimation

    if args.gif:
        from matplotlib.animation import PillowWriter

        anim = FuncAnimation(fig, update, frames=args.steps, interval=80)
        anim.save(args.gif, writer=PillowWriter(fps=12))
        print(f"[render] GIF kaydedildi -> {args.gif}")
        return

    _anim = FuncAnimation(fig, update, frames=args.steps, interval=80)
    plt.show()
