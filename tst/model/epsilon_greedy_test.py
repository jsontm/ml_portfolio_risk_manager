"""Tests for canonical EpsilonGreedy multi-armed bandit."""

from __future__ import annotations

import random

import pytest

from src.model.epsilon_greedy import EpsilonGreedy, StockHistoryArm


def test_uniform_tie_breaking_eliminates_arm0_bias() -> None:
    bandit = EpsilonGreedy(epsilon=0.0, seed=123)
    bandit.initialize(4)
    counts = [0, 0, 0, 0]
    n_draws = 4000
    for _ in range(n_draws):
        counts[bandit.arm_selection()] += 1

    # Each tied arm should be selected ~1000 times (not 4000 for arm 0).
    for c in counts:
        assert 850 < c < 1150


def test_rng_isolation_from_global_random_state() -> None:
    b1 = EpsilonGreedy(epsilon=0.3, seed=77)
    b2 = EpsilonGreedy(epsilon=0.3, seed=77)
    b1.initialize(5)
    b2.initialize(5)

    seq1 = []
    seq2 = []
    for step in range(50):
        random.seed(step * 999)  # mutate global RNG aggressively
        _ = random.random()
        arm1 = b1.arm_selection()
        arm2 = b2.arm_selection()
        seq1.append(arm1)
        seq2.append(arm2)
        b1.update(arm1, 0.01 * arm1)
        b2.update(arm2, 0.01 * arm2)

    assert seq1 == seq2


def test_strict_zero_epsilon_never_explores() -> None:
    bandit = EpsilonGreedy(epsilon=0.0, seed=99)
    bandit.initialize(3)
    bandit.update(1, 0.5)  # Arm 1 is strictly best

    for _ in range(500):
        assert bandit.arm_selection() == 1


def test_validation_rejects_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError, match="epsilon"):
        EpsilonGreedy(-0.1)
    with pytest.raises(ValueError, match="epsilon"):
        EpsilonGreedy(1.1)
    with pytest.raises(ValueError, match="epsilon_decay"):
        EpsilonGreedy(0.2, epsilon_decay=0.0)
    with pytest.raises(ValueError, match="min_epsilon"):
        EpsilonGreedy(0.1, min_epsilon=0.2)
    with pytest.raises(ValueError, match="step_size"):
        EpsilonGreedy(0.1, step_size=0.0)


def test_stationary_convergence_and_initial_exploration() -> None:
    means = [0.01, 0.05, 0.25, -0.02]
    bandit = EpsilonGreedy(epsilon=0.1, seed=42, initial_exploration=True)
    bandit.initialize(len(means))
    rng = random.Random(101)

    # First N pulls must visit all N arms once each.
    first_arms = []
    for _ in range(len(means)):
        arm = bandit.arm_selection()
        first_arms.append(arm)
        bandit.update(arm, means[arm])
    assert set(first_arms) == {0, 1, 2, 3}

    for _ in range(600):
        arm = bandit.arm_selection()
        reward = means[arm] + rng.gauss(0.0, 0.02)
        bandit.update(arm, reward)

    assert bandit.pulls_per_arm[2] == max(bandit.pulls_per_arm)
    assert bandit.avg_vals[2] == pytest.approx(0.25, abs=0.02)


def test_nonstationary_step_size_adapts_faster_than_sample_average() -> None:
    b_const = EpsilonGreedy(epsilon=0.15, seed=7, step_size=0.3)
    b_avg = EpsilonGreedy(epsilon=0.15, seed=7, step_size=None)
    b_const.initialize(2)
    b_avg.initialize(2)

    # Regime 1 (200 steps): Arm 0 yields +1.0, Arm 1 yields 0.0.
    for _ in range(200):
        for b in (b_const, b_avg):
            arm = b.arm_selection()
            b.update(arm, 1.0 if arm == 0 else 0.0)

    # Regime 2 (80 steps): Flip — Arm 1 yields +1.0, Arm 0 yields 0.0.
    const_arm1_picks = 0
    avg_arm1_picks = 0
    for _ in range(80):
        a_c = b_const.arm_selection()
        b_const.update(a_c, 1.0 if a_c == 1 else 0.0)
        const_arm1_picks += int(a_c == 1)

        a_a = b_avg.arm_selection()
        b_avg.update(a_a, 1.0 if a_a == 1 else 0.0)
        avg_arm1_picks += int(a_a == 1)

    assert const_arm1_picks > avg_arm1_picks
    assert b_const.avg_vals[1] > b_const.avg_vals[0]


def test_epsilon_decay_and_stock_history_arm() -> None:
    bandit = EpsilonGreedy(epsilon=0.5, epsilon_decay=0.9, min_epsilon=0.1, seed=1)
    bandit.initialize(2)
    arm_stream = StockHistoryArm([0.01, -0.02, 0.03])
    assert arm_stream.draw(2) == pytest.approx(0.03)

    for _ in range(50):
        bandit.update(0, 0.01)
    assert bandit.epsilon == pytest.approx(0.1, abs=1e-12)
