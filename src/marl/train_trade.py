"""TradeWorld eğitim girişi: takas-tabanlı dünya + iletişim (dil zemini).

Kıyas: --comm vs --no-comm. Başarı imzası:
  - --comm, --no-comm'u YENER (sinyalle ortak bulmak takası artırır -> sağ kalım)
  - mesaj entropisi DÜŞER (semboller tipe/ihtiyaca oturur = dil oluştu)

Çalıştırma:
    python3 -m src.marl.train_trade --envs 32 --agents 8 --resources 4 --comm
"""
from __future__ import annotations

import argparse

from .envs.trade import TradeWorldEnv, TradeConfig
from .envs.vec_env import VectorizedEnv
from .networks import CommunicativeActorCritic
from .vec_comm_mappo import VecCommMAPPOTrainer, VecCommMAPPOConfig
from .utils import resolve_device, set_seed, tail_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--resources", type=int, default=4)
    parser.add_argument("--vocab", type=int, default=16)
    parser.add_argument("--comm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    cfg_env = TradeConfig(n_agents=args.agents, n_resources=args.resources)
    env = VectorizedEnv(args.envs, lambda s: TradeWorldEnv(cfg_env, seed=s), seed=args.seed)
    model = CommunicativeActorCritic(env.obs_dim, env.action_dim, args.vocab, env.global_dim, env.n_agents)
    cfg = VecCommMAPPOConfig(device=device)
    trainer = VecCommMAPPOTrainer(env, model, args.vocab, cfg, use_comm=args.comm, seed=args.seed)

    print(f"TradeWorld  envs={args.envs}  ajan={env.n_agents}  kaynak={args.resources}  vocab={args.vocab}  "
          f"iletisim={'AÇIK' if args.comm else 'KAPALI'}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>9} {'ort_odul':>9} {'takas/adim':>11} {'aclik%':>7} {'akt_ent':>8} {'msj_ent':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += cfg.steps_per_env * args.envs

        mean_ret = tail_mean(trainer.recent_returns, 50)
        mean_trades = tail_mean(trainer.recent_metrics.get("trades", []), 50)
        starve_pct = 100.0 * tail_mean(trainer.recent_metrics.get("starving", []), 50) / env.n_agents
        msg_ent = tail_mean(trainer.recent_msg_entropy, 5)
        print(f"{it:>4} {total_steps:>9} {mean_ret:>9.2f} {mean_trades:>11.2f} "
              f"{starve_pct:>7.1f} {stats['act_entropy']:>8.3f} {msg_ent:>8.3f}")

    print("bitti.")


if __name__ == "__main__":
    main()
