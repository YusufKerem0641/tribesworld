"""Faz 2 eğitim girişi: çok ajanlı commons (iletişim yok).

İzlenecek asıl metrik ödül DEĞİL, "ort_stok": kaynak sağlığı. Bencil
öğrenenler kaynağı tüketirse stok ~0'a iner ve "aclik%" fırlar — tragedy
of the commons. Sürdürülebilir davranış öğrenilirse stok yüksek kalır.

Çalıştırma:  python3 -m src.marl.train_phase2 --agents 2
             python3 -m src.marl.train_phase2 --agents 5
"""
from __future__ import annotations

import argparse

from .envs.commons import CommonsEnv, CommonsConfig
from .networks import CentralizedActorCritic
from .mappo import MAPPOTrainer, MAPPOConfig
from .utils import resolve_device, set_seed, tail_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    env = CommonsEnv(CommonsConfig(n_agents=args.agents), seed=args.seed)
    model = CentralizedActorCritic(env.obs_dim, env.action_dim, env.global_dim, env.n_agents)
    trainer = MAPPOTrainer(env, model, MAPPOConfig(device=device), seed=args.seed)

    print(f"ajan={env.n_agents}  obs_dim={env.obs_dim}  global_dim={env.global_dim}  "
          f"kapasite={env.cfg.capacity}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>8} {'ort_odul':>9} {'ort_stok':>9} {'aclik%':>7} {'entropi':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += trainer.cfg.rollout_steps

        mean_ret = tail_mean(trainer.recent_returns, 20)
        mean_stock = tail_mean(trainer.recent_stock, 20)
        starve_pct = 100.0 * tail_mean(trainer.recent_starve, 20)
        print(f"{it:>4} {total_steps:>8} {mean_ret:>9.2f} {mean_stock:>9.1f} "
              f"{starve_pct:>7.1f} {stats['entropy']:>8.3f}")

    print("bitti.")


if __name__ == "__main__":
    main()
