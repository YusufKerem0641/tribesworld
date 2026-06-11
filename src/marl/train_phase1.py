"""Faz 1 eğitim girişi: tek ajan saf hayatta kalma (iletişim yok).

Amaç bir sağlık kontrolü: PPO döngüsü gerçekten öğreniyor mu? Ortalama
bölüm uzunluğu (= hayatta kalınan adım sayısı) ve ödül zamanla artmalı.
Rastgele politika ~50 adım yaşar; öğrenen politika 200 (üst sınır) yakınına
çıkmalı.

Çalıştırma:  python3 -m src.marl.train_phase1
"""
from __future__ import annotations

import argparse

from .envs.survival import SurvivalEnv, SurvivalConfig
from .networks import ActorCritic
from .ppo import PPOTrainer, PPOConfig
from .utils import resolve_device, set_seed, tail_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")  # auto: CUDA varsa kullan, yoksa cpu
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    env = SurvivalEnv(SurvivalConfig(), seed=args.seed)
    model = ActorCritic(env.obs_dim, env.action_dim)
    trainer = PPOTrainer(env, model, PPOConfig(device=device), seed=args.seed)

    print(f"obs_dim={env.obs_dim}  action_dim={env.action_dim}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>8} {'ort_odul':>9} {'ort_uzunluk':>12} {'entropi':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += trainer.cfg.rollout_steps

        mean_ret = tail_mean(trainer.recent_returns, 20)
        mean_len = tail_mean(trainer.recent_lengths, 20)
        print(f"{it:>4} {total_steps:>8} {mean_ret:>9.2f} {mean_len:>12.1f} {stats['entropy']:>8.3f}")

    print("bitti.")


if __name__ == "__main__":
    main()
