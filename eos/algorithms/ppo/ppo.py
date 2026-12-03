"""Masked PPO-Clip for a single Gymnasium environment with discrete actions.

The learning code knows only observations, rewards, and action masks. It never
imports the satellite scheduling core. ``planner.py`` translates a trained
policy into the project's Planner interface; the experiment layer owns datasets.

One update has three stages: collect transitions with the current policy,
estimate advantages, then reuse that fixed rollout for several gradient passes.
The old action probabilities and masks must stay fixed during those passes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

try:
    import torch
    from torch import nn
    from torch.distributions import Categorical
    from gymnasium import spaces
    from gymnasium.spaces.utils import flatdim, flatten
except ImportError as exc:
    raise ImportError('PPO requires the optional dependencies: pip install -e ".[ppo]"') from exc


CHECKPOINT_VERSION = 1
ENCODING = "gym_flatten_symlog_v1"


@dataclass(frozen=True)
class PPOConfig:
    """Learning settings, independent of environment capacity and evaluation.

    ``rollout_steps`` counts decisions, not complete episodes. ``batch_size``
    controls each gradient step; the final minibatch can be smaller. ``gamma``
    discounts future rewards and ``gae_lambda`` controls advantage smoothing.
    ``clip_range`` limits the policy incentive to change an action's probability.
    These are starting settings, not a claim of tuning for every scenario.
    """

    learning_rate: float = 3e-4
    rollout_steps: int = 2048
    batch_size: int = 256
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_size: int = 128

    def __post_init__(self):
        for name in ("rollout_steps", "batch_size", "update_epochs", "hidden_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("learning_rate", "gamma", "gae_lambda", "clip_range",
                     "entropy_coef", "value_coef", "max_grad_norm"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        for name in ("learning_rate", "max_grad_norm"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("gamma", "gae_lambda"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0 < self.clip_range < 1:
            raise ValueError("clip_range must lie in (0, 1)")
        if self.entropy_coef < 0 or self.value_coef < 0:
            raise ValueError("entropy_coef and value_coef must be nonnegative")


def _space_signature(space) -> dict:
    """Describe feature layout, including Dict order, for checkpoint checks."""
    if isinstance(space, spaces.Dict):
        return {"kind": "Dict", "fields": [
            [name, _space_signature(child)] for name, child in space.spaces.items()
        ]}
    if not isinstance(space, (spaces.Box, spaces.MultiBinary)):
        raise TypeError("PPO observations must use Dict, Box, or MultiBinary spaces")
    return {"kind": type(space).__name__, "shape": list(space.shape),
            "dtype": str(space.dtype)}


def masked_distribution(logits: torch.Tensor, masks: torch.Tensor) -> Categorical:
    """Give unavailable actions zero probability before sampling or scoring.

    The same operation is used for rollout collection AND policy updates. A
    mask is part of the decision state, not a filter applied after sampling.
    """
    if logits.shape != masks.shape or masks.dtype != torch.bool:
        raise ValueError("Action masks must be boolean and match the logits shape")
    if not masks.any(dim=-1).all():
        raise ValueError("Every decision must have at least one available action")
    return Categorical(logits=logits.masked_fill(~masks, torch.finfo(logits.dtype).min))


class ActorCritic(nn.Module):
    """Share two hidden layers between action scores and a state-value estimate."""

    def __init__(self, input_size: int, action_count: int, hidden_size: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(input_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)
        for layer in self.features:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        # Small initial actor scores keep the initial policy close to uniform
        # over available actions, allowing exploration before learning starts.
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.bias)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(observation)
        return self.actor(features), self.critic(features).squeeze(-1)


def compute_gae(rewards, values, next_values, terminated, truncated,
                gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute generalized advantage estimates and critic training targets.

    delta[t] = reward[t] + gamma * V(next_state) - V(state)
    advantage[t] = delta[t] + gamma * lambda * advantage[t + 1]

    There are two DIFFERENT boundaries:
    * Termination is a true task end: V(next_state) contributes zero.
    * Truncation is a time limit: bootstrap from the final observation, but do
      not carry advantages from the new episode across the reset boundary.
    A rollout boundary also bootstraps; it need not end the current episode.
    """
    rewards, values, next_values = (
        np.asarray(items, dtype=np.float32) for items in (rewards, values, next_values)
    )
    terminated = np.asarray(terminated, dtype=bool)
    truncated = np.asarray(truncated, dtype=bool)
    advantages = np.zeros_like(rewards)
    running_advantage = 0.0
    for index in reversed(range(len(rewards))):
        bootstrap = 0.0 if terminated[index] else float(next_values[index])
        delta = float(rewards[index]) + gamma * bootstrap - float(values[index])
        continues = not (terminated[index] or truncated[index])
        running_advantage = delta + gamma * gae_lambda * continues * running_advantage
        advantages[index] = running_advantage
    return advantages, advantages + values


class PPOAgent:
    """Train and run a masked policy through the Gym API.

    The environment must have zero-based Discrete actions and an
    ``action_masks()`` method. This first implementation uses one environment,
    so its rollout loop is explicit and easy to inspect. A saved model is a
    frozen inference artifact, not an exact optimizer/RNG resume checkpoint.
    """

    def __init__(self, env, config: PPOConfig | None = None, *, seed: int = 0,
                 device: str = "cpu"):
        if not isinstance(env.action_space, spaces.Discrete) or env.action_space.start != 0:
            raise TypeError("PPO requires a zero-based Discrete action space")
        if not callable(getattr(env, "action_masks", None)):
            raise TypeError("PPO requires env.action_masks()")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.config = config or PPOConfig()
        self.seed = seed
        self.device = torch.device(device)
        self.observation_space = env.observation_space
        self.observation_signature = _space_signature(self.observation_space)
        self.input_size = flatdim(self.observation_space)
        self.action_count = int(env.action_space.n)
        # Optional Gym extension: equally shaped action spaces may still assign
        # different meanings to an index. Legacy environments/checkpoints use None.
        self.action_semantics = getattr(env, "action_semantics", None)
        self.training_steps = 0
        self.rng = np.random.default_rng(seed)
        self.action_rng = torch.Generator(device=self.device).manual_seed(seed)
        # Initialize on CPU inside a temporary RNG scope. Constructing an agent
        # must not reseed another algorithm's global PyTorch random stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.network = ActorCritic(self.input_size, self.action_count,
                                       self.config.hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.network.parameters(),
                                          lr=self.config.learning_rate, eps=1e-5)

    def _encode(self, observation) -> np.ndarray:
        """Flatten in Gym's declared order and compress large physical units.

        Signed log1p preserves signs, zero, and order. Unlike running mean/std
        normalization, this fixed transform needs no statistics from test data.
        Rewards remain in the environment's original profit units.
        """
        vector = np.asarray(flatten(self.observation_space, observation), dtype=np.float32)
        if vector.shape != (self.input_size,) or not np.isfinite(vector).all():
            raise ValueError("PPO requires finite observations matching its declared space")
        if self.action_semantics == "eos_bench_local_raw_v1":
            return vector
        return np.sign(vector) * np.log1p(np.abs(vector))

    def _decision(self, encoded, mask, *, deterministic: bool):
        observation_tensor = torch.as_tensor(encoded, device=self.device).unsqueeze(0)
        mask_tensor = torch.as_tensor(np.asarray(mask, dtype=bool), device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.network(observation_tensor)
            distribution = masked_distribution(logits, mask_tensor)
            if deterministic:
                action = distribution.probs.argmax(dim=-1)
            else:
                action = torch.multinomial(distribution.probs, 1,
                                           generator=self.action_rng).squeeze(-1)
            return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def predict(self, observation, action_mask, *, deterministic: bool = True) -> int:
        """Choose one valid action; this method never updates model parameters."""
        return self._decision(self._encode(observation), action_mask,
                              deterministic=deterministic)[0]

    def learn(self, env, total_timesteps: int, *,
              reset_options_factory: Callable | None = None,
              on_update: Callable | None = None) -> list[dict]:
        """Collect exactly total_timesteps decisions and update after each rollout.

        ``reset_options_factory(rng)`` optionally selects the next training
        instance by returning Gym reset options. Dataset selection stays outside
        this algorithm. ``on_update(agent, metrics)`` can save or validate using
        a SEPARATE environment; resetting this training env would corrupt its
        partially collected episode.
        """
        if type(total_timesteps) is not int or total_timesteps <= 0:
            raise ValueError("total_timesteps must be a positive integer")
        if (_space_signature(env.observation_space) != self.observation_signature
                or env.action_space.n != self.action_count):
            raise ValueError("Training environment spaces do not match the policy")
        if getattr(env, "action_semantics", None) != self.action_semantics:
            raise ValueError("Training environment action semantics do not match the policy")

        def reset_episode():
            options = reset_options_factory(self.rng) if reset_options_factory else None
            episode_seed = int(self.rng.integers(0, 2**31))
            return env.reset(seed=episode_seed, options=options)[0]

        observation = reset_episode()
        history = []
        steps_collected = 0
        episode_return = 0.0
        while steps_collected < total_timesteps:
            rollout = {name: [] for name in (
                "observations", "masks", "actions", "log_probs", "values",
                "rewards", "next_values", "terminated", "truncated",
            )}
            completed_returns = []
            count = min(self.config.rollout_steps, total_timesteps - steps_collected)
            for _ in range(count):
                encoded = self._encode(observation)
                mask = np.asarray(env.action_masks(), dtype=bool).copy()
                action, log_prob, value = self._decision(encoded, mask, deterministic=False)
                next_observation, reward, terminated, truncated, _ = env.step(action)
                if not np.isfinite(reward):
                    raise ValueError("PPO requires finite rewards")
                next_value = 0.0
                if not terminated:
                    # Read the final state BEFORE reset, also for truncation.
                    with torch.no_grad():
                        _, estimate = self.network(torch.as_tensor(
                            self._encode(next_observation), device=self.device,
                        ).unsqueeze(0))
                    next_value = float(estimate.item())
                transition = dict(
                    observations=encoded, masks=mask, actions=action,
                    log_probs=log_prob, values=value, rewards=float(reward),
                    next_values=next_value, terminated=terminated, truncated=truncated,
                )
                for name, item in transition.items():
                    rollout[name].append(item)
                episode_return += float(reward)
                observation = next_observation
                if terminated or truncated:
                    completed_returns.append(episode_return)
                    episode_return = 0.0
                    observation = reset_episode()

            advantages, returns = compute_gae(
                rollout["rewards"], rollout["values"], rollout["next_values"],
                rollout["terminated"], rollout["truncated"],
                self.config.gamma, self.config.gae_lambda,
            )
            metrics = self._update(rollout, advantages, returns)
            steps_collected += count
            self.training_steps += count
            metrics.update(update=len(history) + 1, training_steps=self.training_steps,
                           rollout_steps=count, completed_episodes=len(completed_returns),
                           mean_episode_return=(float(np.mean(completed_returns))
                                                if completed_returns else None))
            history.append(metrics)
            if on_update is not None:
                on_update(self, dict(metrics))
        return history

    def _update(self, rollout: dict, advantages, returns) -> dict:
        """Optimize the clipped policy objective, value error, and entropy bonus."""
        observations = torch.as_tensor(np.asarray(rollout["observations"]), device=self.device)
        masks = torch.as_tensor(np.asarray(rollout["masks"]), device=self.device)
        actions = torch.as_tensor(rollout["actions"], dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(rollout["log_probs"], device=self.device)
        advantages = torch.as_tensor(advantages, device=self.device)
        returns = torch.as_tensor(returns, device=self.device)
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        totals = dict(policy_loss=0.0, value_loss=0.0, entropy=0.0,
                      approx_kl=0.0, clip_fraction=0.0)
        samples_seen = 0
        for _ in range(self.config.update_epochs):
            indices = self.rng.permutation(len(actions))
            for start in range(0, len(indices), self.config.batch_size):
                batch = torch.as_tensor(indices[start:start + self.config.batch_size], device=self.device)
                logits, values = self.network(observations[batch])
                distribution = masked_distribution(logits, masks[batch])
                log_ratio = distribution.log_prob(actions[batch]) - old_log_probs[batch]
                ratio = log_ratio.exp()
                unclipped = ratio * advantages[batch]
                clipped = ratio.clamp(1 - self.config.clip_range,
                                      1 + self.config.clip_range) * advantages[batch]
                # Optimizers minimize a loss, hence the negative surrogate.
                policy_loss = -torch.minimum(unclipped, clipped).mean()
                value_loss = (values - returns[batch]).square().mean()
                entropy = distribution.entropy().mean()
                loss = (policy_loss + self.config.value_coef * value_loss
                        - self.config.entropy_coef * entropy)
                if not torch.isfinite(loss):
                    raise FloatingPointError("PPO loss became non-finite")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm,
                                         error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    statistics = dict(policy_loss=policy_loss, value_loss=value_loss, entropy=entropy,
                                      approx_kl=((ratio - 1) - log_ratio).mean(),
                                      clip_fraction=((ratio - 1).abs() > self.config.clip_range).float().mean())
                    for name, statistic in statistics.items():
                        totals[name] += float(statistic.item()) * len(batch)
                    samples_seen += len(batch)
        return {name: value / samples_seen for name, value in totals.items()}

    def save(self, path: str | Path, *, metadata: dict | None = None) -> None:
        """Save tensors and plain metadata, with atomic replacement of the file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = dict(
            version=CHECKPOINT_VERSION, encoding=ENCODING, config=asdict(self.config),
            observation_signature=self.observation_signature, action_count=self.action_count,
            action_semantics=self.action_semantics,
            training_steps=self.training_steps, metadata=metadata or {},
            state_dict={name: tensor.detach().cpu() for name, tensor in self.network.state_dict().items()},
        )
        temporary = path.with_name(path.name + ".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(path)

    @staticmethod
    def read_checkpoint(path: str | Path) -> dict:
        """Load tensor-only data; reject incompatible checkpoint/encoding versions."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(checkpoint, dict) or checkpoint.get("version") != CHECKPOINT_VERSION
                or checkpoint.get("encoding") != ENCODING):
            raise ValueError("Unsupported PPO checkpoint format or observation encoding")
        return checkpoint

    @classmethod
    def from_checkpoint(cls, checkpoint: dict, env, *, seed: int = 0, device: str = "cpu"):
        """Verify the public Gym layout before restoring the actor and critic."""
        if (checkpoint.get("observation_signature") != _space_signature(env.observation_space)
                or checkpoint.get("action_count") != env.action_space.n):
            raise ValueError("PPO checkpoint and environment spaces do not match")
        if checkpoint.get("action_semantics") != getattr(env, "action_semantics", None):
            raise ValueError("PPO checkpoint action semantics do not match the environment")
        agent = cls(env, PPOConfig(**checkpoint["config"]), seed=seed, device=device)
        agent.network.load_state_dict(checkpoint["state_dict"])
        agent.network.eval()
        agent.training_steps = int(checkpoint["training_steps"])
        return agent

    @classmethod
    def load(cls, path: str | Path, env, *, seed: int = 0, device: str = "cpu"):
        """Restore a frozen policy for an explicitly supplied Gym environment."""
        return cls.from_checkpoint(cls.read_checkpoint(path), env, seed=seed, device=device)
