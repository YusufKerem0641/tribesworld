"""TribesWorld 2D izleyici: kabileler, bölgeler, kaynak ve temas görünür.

Görsel sözlük:
  soluk mavi/kırmızı zemin = kabile evleri    beyaz zemin = çekişmeli merkez
  yeşil kare   = yiyecek                      mavi/kırmızı daire = kabile-0/1 ajanı
  daire üstü çubuk = enerji                   turuncu çizgi = kabileler arası temas

Çalıştırma:
  python3 -m src.marl.render_tribes --ckpt logs/ckpt_tribes.pt --panels 16 --live
  python3 -m src.marl.render_tribes --ckpt logs/ckpt_tribes.pt --frame logs/tribes.png
"""
from __future__ import annotations

import argparse

import torch

from .envs.grid import manhattan
from .render_common import add_viewer_args, run_viewer

TEAM_COLORS = ["#1d4ed8", "#dc2626"]          # kabile 0 mavi, kabile 1 kırmızı
HOME_TINTS = ["#dbeafe", "#fee2e2"]           # ev zeminleri (soluk)
WALL_COLORS = ["#1e3a8a", "#7f1d1d"]          # duvarlar (koyu takım tonu)
C_FOOD = "#4ade80"
C_CONTACT = "#f97316"


def build_model_and_env(ckpt: dict, n_envs: int, seed: int, device: str):
    from .networks import CentralizedActorCritic
    from .envs.vec_env import VectorizedEnv
    from .envs.tribes import TribesWorldEnv, TribesConfig

    meta = ckpt["env_meta"]
    cfg = TribesConfig(**meta["config"])
    env = VectorizedEnv(n_envs, lambda s: TribesWorldEnv(cfg, seed=s), seed=seed)
    assert env.obs_dim == meta["obs_dim"], (
        f"checkpoint ortam sürümüyle uyumsuz (obs_dim {meta['obs_dim']} != {env.obs_dim}); "
        "yeniden eğitin"
    )
    model = CentralizedActorCritic(
        meta["obs_dim"], meta["action_dim"], meta["global_dim"], meta["n_agents"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, env


def draw_panel(ax, env) -> None:
    import matplotlib.patches as mpatches

    n = env.cfg.grid_size
    zw = env.cfg.zone_width
    ax.clear()
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.invert_yaxis()

    # ev zeminleri (merkez beyaz kalır)
    ax.add_patch(mpatches.Rectangle((-0.5, -0.5), zw, n, color=HOME_TINTS[0], zorder=0))
    ax.add_patch(mpatches.Rectangle((n - zw - 0.5, -0.5), zw, n, color=HOME_TINTS[1], zorder=0))

    # yiyecek
    for cells in env._food.values():
        for (r, c) in cells:
            ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, color=C_FOOD, zorder=1))

    # duvarlar (koyu takım rengi)
    for (r, c), (t, _) in env._walls.items():
        ax.add_patch(mpatches.Rectangle((c - 0.5, r - 0.5), 1, 1, color=WALL_COLORS[int(t)], zorder=3))

    # kabileler arası temas çizgileri
    for i in range(env.n_agents):
        for j in range(i + 1, env.n_agents):
            if env.teams[i] != env.teams[j] and manhattan(env._agents[i], env._agents[j]) <= 1:
                (r1, c1), (r2, c2) = env._agents[i], env._agents[j]
                ax.plot([c1, c2], [r1, r2], "-", color=C_CONTACT, lw=2.0, alpha=0.8, zorder=2)

    # ajanlar + enerji çubuğu
    for i, (r, c) in enumerate(env._agents):
        ax.add_patch(mpatches.Circle((c, r), 0.32, color=TEAM_COLORS[int(env.teams[i])], zorder=4))
        e = env._energy[i] / env.cfg.max_energy
        ax.add_patch(mpatches.Rectangle((c - 0.4, r - 0.48), 0.8 * e, 0.08, color="#111827", zorder=5))


def policy_step(model, env, device: str) -> None:
    """Tüm ortamlara eğitilmiş politikayla tek adım attır."""
    M, N = env.n_envs, env.n_agents
    obs_t = torch.as_tensor(env.last_obs.reshape(M * N, -1), dtype=torch.float32, device=device)
    with torch.no_grad():
        action, _ = model.act(obs_t)
    env.step(action.cpu().numpy().reshape(M, N))


def main() -> None:
    parser = argparse.ArgumentParser()
    add_viewer_args(parser)
    args = parser.parse_args()

    from .checkpoint import load_checkpoint
    ckpt = load_checkpoint(args.ckpt, device=args.device)
    model, env = build_model_and_env(ckpt, args.panels, args.seed, args.device)
    env.reset()
    meta = ckpt["env_meta"]
    print(f"[render] ckpt={args.ckpt}  panel={args.panels}  ajan={meta['n_agents']}  "
          f"alpha={meta['config']['alpha']}")
    run_viewer(env, model, draw_panel, policy_step, args, "Kabileler — çok ortam izleyici")


if __name__ == "__main__":
    main()
