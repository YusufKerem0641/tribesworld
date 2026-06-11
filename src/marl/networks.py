"""Ajan beyni: CTDE aktör-kritik (merkezî eğitim, dağıtık yürütme).

Aktör yalnızca YEREL gözlemi görür; kritik KÜRESEL durumu + ajan kimliğini
(one-hot) görür. Aktör tüm ajanlarca paylaşılır (parameter sharing): tek
beyin, ayrı deneyim. Merkezî kritik, çok ajanlı kararsızlığı
(non-stationarity) bastırır — her ajan için ayrı değer kestirir.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Categorical


def orthogonal_init(module: nn.Module) -> None:
    """Gizli katman init'i: ortogonal, PPO'da stabiliteyi belirgin artırır."""
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=2 ** 0.5)
        nn.init.constant_(module.bias, 0.0)


def init_head(linear: nn.Linear, gain: float = 0.01) -> None:
    """Çıkış başı init'i: politika küçük başlasın (gain=0.01), değer gain=1."""
    nn.init.orthogonal_(linear.weight, gain=gain)
    nn.init.constant_(linear.bias, 0.0)


def mlp(in_dim: int, hidden: int, out_dim: int | None = None) -> nn.Sequential:
    """İki gizli katmanlı Tanh MLP; out_dim verilirse sona çıkış katmanı ekler."""
    layers: list[nn.Module] = [
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
    ]
    if out_dim is not None:
        layers.append(nn.Linear(hidden, out_dim))
    return nn.Sequential(*layers)


class CentralizedActorCritic(nn.Module):
    def __init__(
        self, obs_dim: int, action_dim: int, global_dim: int, n_agents: int, hidden: int = 128
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.actor = mlp(obs_dim, hidden)
        self.policy_head = nn.Linear(hidden, action_dim)
        self.critic = mlp(global_dim + n_agents, hidden, out_dim=1)

        self.apply(orthogonal_init)
        init_head(self.policy_head, gain=0.01)

    def policy_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.actor(obs))

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Yerel gözlemden eylem örnekle; (action, logprob) döndür."""
        dist = Categorical(logits=self.policy_logits(obs))
        action = dist.sample()
        return action, dist.log_prob(action)

    def get_value(self, global_state: torch.Tensor, agent_onehot: torch.Tensor) -> torch.Tensor:
        """Merkezî kritik: küresel durum + ajan kimliği -> değer."""
        return self.critic(torch.cat([global_state, agent_onehot], dim=-1)).squeeze(-1)

    def evaluate(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        global_state: torch.Tensor,
        agent_onehot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MAPPO güncellemesi için: (logprob, entropy, value)."""
        dist = Categorical(logits=self.policy_logits(obs))
        value = self.get_value(global_state, agent_onehot)
        return dist.log_prob(actions), dist.entropy(), value
