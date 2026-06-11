"""TribesWorld eğitim girişi (Empire-lite): 2 kabile, bölgesel rekabet.

Anahtar deney: --alpha taraması.
  alpha=1.0 -> tam bencil (commons temel çizgisi; merkez trajedisi beklenir)
  alpha<1   -> kabile-içi işbirliği baskısı; kabileler ARASI rekabet sürer.
İzlenecek: stok_c (merkez sağlığı — çöküyor mu?), aclik%, temas (sınır sürtünmesi).

Çalıştırma:
    python3 -m src.marl.train_tribes --envs 32 --alpha 1.0 --device cuda
    python3 -m src.marl.train_tribes --envs 32 --alpha 0.3 --device cuda --save logs/ckpt_tribes.pt
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from .envs.tribes import TribesWorldEnv, TribesConfig
from .envs.vec_env import VectorizedEnv
from .networks import CentralizedActorCritic
from .vec_mappo import VecMAPPOTrainer, VecMAPPOConfig
from .utils import resolve_device, set_seed, tail_mean
from .checkpoint import save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--per-team", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.5, help="ödül karışımı: bireysel pay (1=bencil)")
    parser.add_argument("--build", action=argparse.BooleanOptionalAction, default=True,
                        help="duvar inşa eylemleri; --no-build = ablasyon")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save", type=str, default=None, help="eğitim sonunda checkpoint yolu (.pt)")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    cfg_env = TribesConfig(n_per_team=args.per_team, alpha=args.alpha, enable_build=args.build)
    env = VectorizedEnv(args.envs, lambda s: TribesWorldEnv(cfg_env, seed=s), seed=args.seed)
    model = CentralizedActorCritic(env.obs_dim, env.action_dim, env.global_dim, env.n_agents)
    cfg = VecMAPPOConfig(device=device)
    trainer = VecMAPPOTrainer(env, model, cfg, seed=args.seed)

    print(f"Tribes  envs={args.envs}  kabile=2x{args.per_team}  alpha={args.alpha}  "
          f"insa={'AÇIK' if args.build else 'KAPALI'}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>9} {'ort_odul':>9} {'stok_c':>7} {'stok_ev':>8} "
          f"{'aclik%':>7} {'temas':>6} {'duvar':>6} {'sinir':>6} {'akt_ent':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += cfg.steps_per_env * args.envs

        mean_ret = tail_mean(trainer.recent_returns, 50)
        stok_c = tail_mean(trainer.recent_metrics.get("stok_c", []), 50)
        stok_ev = tail_mean(trainer.recent_metrics.get("stok_ev", []), 50)
        starv = (tail_mean(trainer.recent_metrics.get("starv0", []), 50)
                 + tail_mean(trainer.recent_metrics.get("starv1", []), 50))
        starve_pct = 100.0 * starv / env.n_agents
        temas = tail_mean(trainer.recent_metrics.get("temas", []), 50)
        duvar = tail_mean(trainer.recent_metrics.get("duvar", []), 50)
        sinir = tail_mean(trainer.recent_metrics.get("duvar_sinir", []), 50)
        print(f"{it:>4} {total_steps:>9} {mean_ret:>9.2f} {stok_c:>7.1f} {stok_ev:>8.1f} "
              f"{starve_pct:>7.1f} {temas:>6.2f} {duvar:>6.1f} {sinir:>6.1f} {stats['act_entropy']:>8.3f}")

    print("bitti.")

    if args.save:
        save_checkpoint(args.save, model, {
            "env": "tribes",
            "config": asdict(cfg_env),
            "obs_dim": env.obs_dim,
            "action_dim": env.action_dim,
            "global_dim": env.global_dim,
            "n_agents": env.n_agents,
        })


if __name__ == "__main__":
    main()
