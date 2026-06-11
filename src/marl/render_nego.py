"""Çok-ortam 2D izleyici (nego): eğitilmiş politikayı panel ızgarasında oynatır.

Kullanıcı isteği: "birçok oyunu aynı anda" + "hızlı eğitimi yavaşlatmasın".
-> Render eğitimden AYRI bir script. K paralel ortamı NxN panel olarak çizer.

Görsel sözlük:
  açık renkli kare = kaynak (tip rengine göre)   koyu daire = ajan (uzmanlık rengi)
  kırmızı çizgi    = pazarlık eden çift          ajan üstü çubuklar = envanter

Modlar:
  --live            canlı pencere (FuncAnimation; GUI backend gerekir)
  --gif PATH        animasyonu GIF kaydet (pillow)
  --frame PATH      tek kare PNG kaydet (headless test; --warmup adım sonra)

Çalıştırma:
  python3 -m src.marl.render_nego --ckpt logs/ckpt_nego.pt --panels 16 --live
  python3 -m src.marl.render_nego --ckpt logs/ckpt_nego.pt --panels 16 --gif logs/nego.gif
"""
from __future__ import annotations

import argparse

import torch

from .render_common import add_viewer_args, run_viewer

# kaynak ve ajan renk paletleri (kaynak tipi indeksiyle; R<=4 için yeterli)
RES_COLORS = ["#93c5fd", "#86efac", "#fcd34d", "#f9a8d4"]   # su, yiyecek, yakıt, ilaç
AGENT_COLORS = ["#1d4ed8", "#15803d", "#b45309", "#be185d"]
C_LINK = "#ef4444"      # pazarlık çizgisi (kırmızı)


def build_model_and_env(ckpt: dict, n_envs: int, seed: int, device: str):
    from .networks import CommunicativeActorCritic
    from .envs.vec_env import VectorizedEnv
    from .envs.nego_trade import NegotiationTradeEnv, NegoConfig

    meta = ckpt["env_meta"]
    if "config" in meta:
        cfg = NegoConfig(**meta["config"])     # eğitimdekiyle birebir aynı dinamik
    else:
        # eski checkpoint'ler (config'siz meta): bilinen alanlardan kur
        cfg = NegoConfig(n_agents=meta["n_agents"], n_resources=meta["n_resources"])
    env = VectorizedEnv(n_envs, lambda s: NegotiationTradeEnv(cfg, seed=s), seed=seed)
    model = CommunicativeActorCritic(
        meta["obs_dim"], meta["action_dim"], meta["offer_levels"],
        meta["global_dim"], meta["n_agents"], comm_input_dim=0,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, env, meta


def draw_panel(ax, env) -> None:
    """Tek bir NegotiationTradeEnv'i ax üzerine çiz."""
    import matplotlib.patches as mpatches

    n = env.cfg.grid_size
    ax.clear()
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()   # satır 0 üstte

    # kaynaklar (tüm tipler, palet rengiyle)
    for rtype, cells in env._res.items():
        for (r, c) in cells:
            ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, color=RES_COLORS[rtype % len(RES_COLORS)]))

    # pazarlık çizgileri
    partner = env._match_partners()
    for i in range(env.n_agents):
        j = int(partner[i])
        if j > i:
            (r1, c1), (r2, c2) = env._agents[i], env._agents[j]
            ax.plot([c1, c2], [r1, r2], "-", color=C_LINK, lw=1.5, alpha=0.7, zorder=2)

    # ajanlar + envanter çubukları
    bar_w = 0.8 / env.R
    for i, (r, c) in enumerate(env._agents):
        sp = int(env.specialty[i])
        ax.add_patch(mpatches.Circle((c, r), 0.32, color=AGENT_COLORS[sp % len(AGENT_COLORS)], zorder=4))
        inv = env._inv[i] / env.cfg.max_inventory
        for k in range(env.R):
            ax.add_patch(mpatches.Rectangle(
                (c - 0.4 + k * bar_w, r - 0.48), bar_w * 0.9 * inv[k], 0.08,
                color=RES_COLORS[k % len(RES_COLORS)], zorder=5,
            ))


def policy_step(model, env, device: str) -> None:
    """Tüm ortamlara eğitilmiş politikayla tek adım attır."""
    obs = env.last_obs
    M, N = env.n_envs, env.n_agents
    obs_flat = torch.as_tensor(obs.reshape(M * N, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        action, _, offer, _ = model.act(obs_flat)
    actions = action.cpu().numpy().reshape(M, N)
    offers = offer.cpu().numpy().reshape(M, N)
    env.step(actions, offers)   # env.last_obs güncellenir


def main() -> None:
    parser = argparse.ArgumentParser()
    add_viewer_args(parser)
    args = parser.parse_args()

    from .checkpoint import load_checkpoint
    ckpt = load_checkpoint(args.ckpt, device=args.device)
    model, env, meta = build_model_and_env(ckpt, args.panels, args.seed, args.device)
    env.reset()
    print(f"[render] ckpt={args.ckpt}  panel={args.panels}  ajan={meta['n_agents']}  kaynak={meta['n_resources']}")
    run_viewer(env, model, draw_panel, policy_step, args, "Müzakere ajanları — çok ortam izleyici")


if __name__ == "__main__":
    main()
