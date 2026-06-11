"""Ajan beyinleri: aktör-kritik ağ aileleri.

- ActorCritic: tek ajan (Faz 1).
- CentralizedActorCritic: CTDE — yerel aktör + küresel kritik (Faz 2).
- CommunicativeActorCritic: CTDE + ikinci kategorik baş (mesaj VEYA teklif; Faz 3+).

Ortak yapı taşları (init/MLP) module-level yardımcılarda — tek yerden değişir.
Faz 2/3'te kısmi gözlenebilirlik derinleşince buraya GRU (bellek) eklenecek.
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


class ActorCritic(nn.Module):
    """Tek ajan: paylaşımlı gövde + politika ve değer başları (Faz 1)."""

    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.body = mlp(obs_dim, hidden)
        self.policy_head = nn.Linear(hidden, action_dim)
        self.value_head = nn.Linear(hidden, 1)

        self.apply(orthogonal_init)
        init_head(self.policy_head, gain=0.01)
        init_head(self.value_head, gain=1.0)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(obs)
        return self.policy_head(h), self.value_head(h).squeeze(-1)

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Eylem örnekle; (action, logprob, value) döndür (rollout toplama için)."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action, dist.log_prob(action), value

    def evaluate(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PPO güncellemesi için: (logprob, entropy, value)."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)
        return dist.log_prob(actions), dist.entropy(), value


class CentralizedActorCritic(nn.Module):
    """CTDE (Faz 2): aktör yalnızca YEREL gözlemi görür (dağıtık yürütme);
    kritik KÜRESEL durumu + ajan kimliğini (one-hot) görür (merkezî eğitim).

    Aktör tüm ajanlarca paylaşılır (parameter sharing): tek beyin, ayrı
    deneyim. Merkezî kritik, çok ajanlı kararsızlığı (non-stationarity)
    bastırır — her ajan için ayrı değer kestirir (one-hot ile ayrışır).
    """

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


class CommunicativeActorCritic(nn.Module):
    """Faz 3+: CTDE + ikinci kategorik baş. İki kullanım:

    - MESAJ modu: aktör, gözleme ek diğer ajanların ÖNCEKİ mesajlarını
      (one-hot) görür; her adım eylem + sembol üretir (RIAL tarzı).
    - TEKLİF modu (comm_input_dim=0): augment yok; ikinci baş bağlayıcı
      takas teklifi üretir, doğrudan env.step(actions, offers)'a gider.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        vocab_size: int,
        global_dim: int,
        n_agents: int,
        hidden: int = 128,
        comm_input_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.n_agents = n_agents
        self.vocab_size = vocab_size
        # comm_input_dim: gözleme eklenen ek girdi boyutu. Mesaj modu için
        # (n_agents-1)*vocab (diğerlerinin sinyalleri); teklif modu için 0.
        if comm_input_dim is None:
            comm_input_dim = (n_agents - 1) * vocab_size
        self.aug_obs_dim = obs_dim + comm_input_dim
        self.actor = mlp(self.aug_obs_dim, hidden)
        self.action_head = nn.Linear(hidden, action_dim)
        self.message_head = nn.Linear(hidden, vocab_size)
        self.critic = mlp(global_dim + n_agents, hidden, out_dim=1)

        self.apply(orthogonal_init)
        init_head(self.action_head, gain=0.01)
        init_head(self.message_head, gain=0.01)

    def _heads(self, aug_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.actor(aug_obs)
        return self.action_head(h), self.message_head(h)

    def act(
        self, aug_obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(action, action_logp, message, message_logp) döndür."""
        a_logits, m_logits = self._heads(aug_obs)
        a_dist, m_dist = Categorical(logits=a_logits), Categorical(logits=m_logits)
        action, message = a_dist.sample(), m_dist.sample()
        return action, a_dist.log_prob(action), message, m_dist.log_prob(message)

    def get_value(self, global_state: torch.Tensor, agent_onehot: torch.Tensor) -> torch.Tensor:
        return self.critic(torch.cat([global_state, agent_onehot], dim=-1)).squeeze(-1)

    def evaluate(
        self,
        aug_obs: torch.Tensor,
        actions: torch.Tensor,
        messages: torch.Tensor,
        global_state: torch.Tensor,
        agent_onehot: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(action_logp, action_entropy, message_logp, message_entropy, value)."""
        a_logits, m_logits = self._heads(aug_obs)
        a_dist, m_dist = Categorical(logits=a_logits), Categorical(logits=m_logits)
        value = self.get_value(global_state, agent_onehot)
        return (
            a_dist.log_prob(actions),
            a_dist.entropy(),
            m_dist.log_prob(messages),
            m_dist.entropy(),
            value,
        )
