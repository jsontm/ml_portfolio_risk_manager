"""Canonical Epsilon-Greedy multi-armed bandit (Sutton & Barto Ch. 2.2 & 2.5)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


class EpsilonGreedy:
    """Epsilon-greedy bandit with isolated RNG, uniform tie-breaking, and non-stationary options."""

    def __init__(
        self,
        epsilon: float,
        pulls_per_arm: Sequence[int] | None = None,
        avg_vals: Sequence[float] | None = None,
        *,
        seed: int | None = None,
        initial_exploration: bool = False,
        epsilon_decay: float = 1.0,
        min_epsilon: float = 0.0,
        step_size: float | None = None,
    ) -> None:
        if not math.isfinite(epsilon) or not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon!r}.")
        if not math.isfinite(epsilon_decay) or not (0.0 < epsilon_decay <= 1.0):
            raise ValueError(f"epsilon_decay must be in (0, 1], got {epsilon_decay!r}.")
        if not math.isfinite(min_epsilon) or not (0.0 <= min_epsilon <= epsilon):
            raise ValueError(
                f"min_epsilon must be in [0, epsilon={epsilon}], got {min_epsilon!r}."
            )
        if step_size is not None and (not math.isfinite(step_size) or not (0.0 < step_size <= 1.0)):
            raise ValueError(f"step_size must be in (0, 1] when provided, got {step_size!r}.")

        pulls = list(pulls_per_arm) if pulls_per_arm is not None else []
        vals = [float(v) for v in avg_vals] if avg_vals is not None else []
        if len(pulls) != len(vals):
            raise ValueError(
                f"pulls_per_arm ({len(pulls)}) and avg_vals ({len(vals)}) must have equal length."
            )

        self.initial_epsilon: float = float(epsilon)
        self.epsilon: float = float(epsilon)
        self.pulls_per_arm: list[int] = pulls
        self.avg_vals: list[float] = vals
        self.initial_exploration: bool = bool(initial_exploration)
        self.epsilon_decay: float = float(epsilon_decay)
        self.min_epsilon: float = float(min_epsilon)
        self.step_size: float | None = float(step_size) if step_size is not None else None
        self.step_count: int = 0
        self._rng: random.Random = random.Random(seed)

    def initialize(self, n_arms: int) -> None:
        """Reset arm statistics for ``n_arms`` arms."""
        if n_arms < 1:
            raise ValueError(f"n_arms must be >= 1, got {n_arms!r}.")
        self.pulls_per_arm = [0] * n_arms
        self.avg_vals = [0.0] * n_arms
        self.epsilon = self.initial_epsilon
        self.step_count = 0

    def arm_selection(self) -> int:
        """Select an arm using epsilon-greedy exploration with uniform random tie-breaking."""
        n_arms = len(self.avg_vals)
        if n_arms == 0:
            raise ValueError("EpsilonGreedy has no arms; call initialize(n_arms) first.")

        if self.initial_exploration:
            unpulled = [idx for idx, count in enumerate(self.pulls_per_arm) if count == 0]
            if unpulled:
                return self._rng.choice(unpulled)

        # With probability epsilon, explore uniformly across all arms (including the greedy arm).
        if self._rng.random() < self.epsilon:
            return self._rng.randrange(n_arms)

        # Exploit, breaking ties among argmax arms uniformly at random (Sutton & Barto 2.2).
        max_val = max(self.avg_vals)
        best_arms = [idx for idx, val in enumerate(self.avg_vals) if val == max_val]
        return self._rng.choice(best_arms)

    def update(self, chosen_arm: int, reward: float) -> None:
        """Update value estimate for ``chosen_arm`` from observed ``reward``."""
        if not (0 <= chosen_arm < len(self.avg_vals)):
            raise IndexError(
                f"chosen_arm {chosen_arm} out of bounds for {len(self.avg_vals)} arms."
            )
        if not math.isfinite(reward):
            raise ValueError(f"reward must be finite, got {reward!r}.")

        self.pulls_per_arm[chosen_arm] += 1
        self.step_count += 1
        current_q = self.avg_vals[chosen_arm]

        if self.step_size is not None:
            # Constant step-size recency-weighted update (Sutton & Barto Ch. 2.5).
            self.avg_vals[chosen_arm] = current_q + self.step_size * (reward - current_q)
        else:
            pulls = self.pulls_per_arm[chosen_arm]
            self.avg_vals[chosen_arm] = current_q + (reward - current_q) / float(pulls)

        if self.epsilon_decay < 1.0:
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


class StockHistoryArm:
    """Historical return stream wrapper representing a single bandit arm."""

    def __init__(self, gains: Sequence[float]) -> None:
        self.gains: list[float] = [float(g) for g in gains]

    def draw(self, ind: int) -> float:
        """Return historical gain at index ``ind``."""
        return self.gains[ind]
