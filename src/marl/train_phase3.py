"""Faz 3 eğitim girişi: çok ajanlı commons + iletişim kanalı.

Soru: ajanlar kendi sembolik dillerini icat edip çöküşü önleyebilir mi?
Temiz kıyas için aynı kodla iki koşu yap:
    python3 -m src.marl.train_phase3 --agents 5 --comm
    python3 -m src.marl.train_phase3 --agents 5 --no-comm   (Faz 2 çöküş temel çizgisi)

İzlenecek metrikler: ort_stok (kaynak sağlığı), aclik%, ve msj_ent (mesaj
sembol dağılımının entropisi — kanal çeşitli mi kullanılıyor?).
"""
from __future__ import annotations

import argparse

from .envs.commons import CommonsEnv, CommonsConfig
from .networks import CommunicativeActorCritic
from .comm_mappo import CommMAPPOTrainer, CommMAPPOConfig
from .utils import resolve_device, set_seed, tail_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--vocab", type=int, default=16)
    parser.add_argument("--comm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    env = CommonsEnv(CommonsConfig(n_agents=args.agents), seed=args.seed)
    model = CommunicativeActorCritic(env.obs_dim, env.action_dim, args.vocab, env.global_dim, env.n_agents)
    trainer = CommMAPPOTrainer(env, model, args.vocab, CommMAPPOConfig(device=device),
                               use_comm=args.comm, seed=args.seed)

    print(f"ajan={env.n_agents}  vocab={args.vocab}  iletisim={'AÇIK' if args.comm else 'KAPALI'}  "
          f"kapasite={env.cfg.capacity}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>8} {'ort_odul':>9} {'ort_stok':>9} {'aclik%':>7} {'akt_ent':>8} {'msj_ent':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += trainer.cfg.rollout_steps

        mean_ret = tail_mean(trainer.recent_returns, 20)
        mean_stock = tail_mean(trainer.recent_stock, 20)
        starve_pct = 100.0 * tail_mean(trainer.recent_starve, 20)
        msg_ent = tail_mean(trainer.recent_msg_entropy, 5)
        print(f"{it:>4} {total_steps:>8} {mean_ret:>9.2f} {mean_stock:>9.1f} "
              f"{starve_pct:>7.1f} {stats['act_entropy']:>8.3f} {msg_ent:>8.3f}")

    print("bitti.")


if __name__ == "__main__":
    main()
