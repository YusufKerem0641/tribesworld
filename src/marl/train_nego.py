"""Müzakere + hafıza eğitim girişi: çok turlu pazarlık, partner itibarı.

Ajan her adım hareket + müzakere eylemi (0=kabul/elsıkış, 1..max_offer=teklif)
üretir. Bitişik tamamlayıcı çiftler tur tur pazarlık eder; her ajan partnerinin
geçmiş cömertliğini (itibar) gözlemler -> reciprocity öğrenilebilir.

Bilinen sonuç: müzakere protokolü tek-atış pazarlığın cimrileşme sarmalını
çözer (teklif ~2.3 kararlı, açlık ~%2.5); itibar hafızası bu kurulumda marjinal.

Çalıştırma:
    python3 -m src.marl.train_nego --envs 32 --agents 4 --device cuda --save logs/ckpt_nego.pt
"""
from __future__ import annotations

import argparse
from dataclasses import asdict

from .envs.nego_trade import NegotiationTradeEnv, NegoConfig
from .envs.vec_env import VectorizedEnv
from .networks import CommunicativeActorCritic
from .vec_comm_mappo import VecCommMAPPOTrainer, VecCommMAPPOConfig
from .utils import resolve_device, set_seed, tail_mean
from .checkpoint import save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--resources", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-memory", action="store_true", help="itibar hafızasını sıfırla (ablasyon)")
    parser.add_argument("--save", type=str, default=None, help="eğitim sonunda checkpoint yolu (.pt)")
    args = parser.parse_args()

    device = resolve_device(args.device)
    set_seed(args.seed)
    cfg_env = NegoConfig(n_agents=args.agents, n_resources=args.resources)
    if args.no_memory:
        cfg_env.rep_alpha = 0.0   # itibar hiç güncellenmez -> hafıza yok (ablasyon)
    env = VectorizedEnv(args.envs, lambda s: NegotiationTradeEnv(cfg_env, seed=s), seed=args.seed)
    offer_levels = cfg_env.max_offer + 1   # 0=kabul, 1..max_offer=teklif
    model = CommunicativeActorCritic(
        env.obs_dim, env.action_dim, offer_levels, env.global_dim, env.n_agents, comm_input_dim=0
    )
    cfg = VecCommMAPPOConfig(device=device, msg_entropy_coef=0.02)  # müzakere başı entropisi
    trainer = VecCommMAPPOTrainer(env, model, offer_levels, cfg, mode="offer", seed=args.seed)

    mem = "KAPALI(ablasyon)" if args.no_memory else "AÇIK"
    print(f"Muzakere  envs={args.envs}  ajan={env.n_agents}  kaynak={args.resources}  "
          f"teklif_seviye={offer_levels}  hafiza={mem}  cihaz={device}")
    print(f"{'iter':>4} {'adim':>9} {'ort_odul':>9} {'takas/adim':>11} {'hacim':>8} "
          f"{'ort_teklif':>11} {'aclik%':>7} {'tkl_ent':>8}")
    total_steps = 0
    for it in range(1, args.iterations + 1):
        batch = trainer.collect_rollout()
        stats = trainer.update(batch)
        total_steps += cfg.steps_per_env * args.envs

        mean_ret = tail_mean(trainer.recent_returns, 50)
        mean_trades = tail_mean(trainer.recent_metrics.get("trades", []), 50)
        mean_vol = tail_mean(trainer.recent_metrics.get("volume", []), 50)
        starve_pct = 100.0 * tail_mean(trainer.recent_metrics.get("starving", []), 50) / env.n_agents
        offer_mean = tail_mean(trainer.recent_offer_mean, 5)
        print(f"{it:>4} {total_steps:>9} {mean_ret:>9.2f} {mean_trades:>11.2f} {mean_vol:>8.2f} "
              f"{offer_mean:>11.3f} {starve_pct:>7.1f} {stats['msg_entropy']:>8.3f}")

    print("bitti.")

    if args.save:
        save_checkpoint(args.save, model, {
            "env": "nego",
            "config": asdict(cfg_env),     # render, ortamı eğitimdekiyle AYNI dinamikle kurar
            "obs_dim": env.obs_dim,
            "action_dim": env.action_dim,
            "offer_levels": offer_levels,
            "global_dim": env.global_dim,
            "n_agents": env.n_agents,
            "n_resources": args.resources,
        })


if __name__ == "__main__":
    main()
