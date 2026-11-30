"""Tests for canonical FollowTheRegularizedLeader algorithms and bug regressions."""

from __future__ import annotations

import math

import pytest

from src.model.follow_the_regularized_leader import FollowTheRegularizedLeader


def test_zero_initialization_and_update_before_predict() -> None:
    model = FollowTheRegularizedLeader(
        alpha=0.1,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        features=3,
        reg_func="FTRL_PROXIMAL",
        loss="squared",
    )
    assert model.z == [0.0, 0.0, 0.0]
    assert model.n == [0.0, 0.0, 0.0]
    assert model.get_weights() == [0.0, 0.0, 0.0]

    # Updating before calling predict() must not raise KeyError.
    loss = model.update(0.0, 1.0, [1.0, 2.0, -1.0])
    assert math.isclose(loss, 0.5, rel_tol=1e-12)
    assert model.count == 1
    assert all(w != 0.0 for w in model.get_weights())


def test_duplicate_indices_are_deduplicated() -> None:
    m_dedup = FollowTheRegularizedLeader(
        alpha=0.1,
        beta=1.0,
        l1=0.0,
        l2=0.5,
        features=2,
        reg_func="OPG",
        indices=[0, 0, 1, 0],
        loss="logistic",
    )
    m_clean = FollowTheRegularizedLeader(
        alpha=0.1,
        beta=1.0,
        l1=0.0,
        l2=0.5,
        features=2,
        reg_func="FTRL_PROXIMAL",
        indices=[0, 1],
        loss="logistic",
    )
    assert m_dedup.indices == [0, 1]
    assert m_dedup.reg_func == "FTRL_PROXIMAL"

    for y in (1.0, 0.0, 1.0, 1.0):
        p1 = m_dedup.predict()
        p2 = m_clean.predict()
        assert math.isclose(p1, p2, abs_tol=1e-15)
        m_dedup.update(p1, y)
        m_clean.update(p2, y)

    assert m_dedup.get_weights() == pytest.approx(m_clean.get_weights(), abs=1e-15)


def test_exact_hand_computed_ftrl_proximal_steps() -> None:
    alpha, beta, l1, l2 = 0.2, 1.0, 0.1, 0.5
    model = FollowTheRegularizedLeader(
        alpha=alpha,
        beta=beta,
        l1=l1,
        l2=l2,
        features=2,
        reg_func="FTRL_PROXIMAL",
        loss="squared",
    )

    # Step 1: x = [1.0, -2.0], y = 1.0, pred = 0.0 -> dL/ds = -1.0 -> g = [-1.0, 2.0]
    x1 = [1.0, -2.0]
    p1 = model.predict(x1)
    assert p1 == 0.0
    model.update(p1, 1.0, x1)

    g1 = [-1.0, 2.0]
    n1 = [g * g for g in g1]
    z1 = list(g1)  # w0 = 0 so sigma * w0 = 0
    w1 = [
        -((z_i - math.copysign(l1, z_i)) / ((beta + math.sqrt(n_i)) / alpha + l2))
        for z_i, n_i in zip(z1, n1, strict=True)
    ]
    assert model.z == pytest.approx(z1, abs=1e-15)
    assert model.n == pytest.approx(n1, abs=1e-15)
    assert model.get_weights() == pytest.approx(w1, abs=1e-15)

    # Step 2: x = [0.5, 1.0], y = -0.5
    x2 = [0.5, 1.0]
    p2 = model.predict(x2)
    expected_p2 = w1[0] * x2[0] + w1[1] * x2[1]
    assert p2 == pytest.approx(expected_p2, abs=1e-15)
    model.update(p2, -0.5, x2)

    err2 = expected_p2 - (-0.5)
    g2 = [err2 * x_i for x_i in x2]
    n2 = [n_old + g * g for n_old, g in zip(n1, g2, strict=True)]
    sigmas = [
        (math.sqrt(n_new) - math.sqrt(n_old)) / alpha
        for n_old, n_new in zip(n1, n2, strict=True)
    ]
    z2 = [z_old + g - s * w_old for z_old, g, s, w_old in zip(z1, g2, sigmas, w1, strict=True)]
    w2 = [
        0.0
        if abs(z_i) <= l1
        else -((z_i - math.copysign(l1, z_i)) / ((beta + math.sqrt(n_i)) / alpha + l2))
        for z_i, n_i in zip(z2, n2, strict=True)
    ]
    assert model.z == pytest.approx(z2, abs=1e-15)
    assert model.n == pytest.approx(n2, abs=1e-15)
    assert model.get_weights() == pytest.approx(w2, abs=1e-15)


@pytest.mark.parametrize("loss", ["logistic", "squared", "huber"])
def test_mcmahan_2011_theorem4_ftrl_proximal_equals_fobos_when_unregularized(loss: str) -> None:
    """McMahan (2011) Theorem 4: FTRL-Proximal == FOBOS identically when l1 == l2 == 0."""
    m_ftrl = FollowTheRegularizedLeader(
        alpha=0.15,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        features=4,
        reg_func="FTRL_PROXIMAL",
        loss=loss,
        huber_delta=0.25,
    )
    m_fobos = FollowTheRegularizedLeader(
        alpha=0.15,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        features=4,
        reg_func="OPGD",  # alias for FOBOS
        loss=loss,
        huber_delta=0.25,
    )
    assert m_fobos.reg_func == "FOBOS"

    for step in range(40):
        x = [
            1.0,
            math.sin(0.3 * step),
            math.cos(0.7 * step),
            0.5 if step % 2 == 0 else -0.8,
        ]
        y = float(step % 2) if loss == "logistic" else 0.4 * math.sin(step) - 0.2
        p_ftrl = m_ftrl.predict(x)
        p_fobos = m_fobos.predict(x)
        assert abs(p_ftrl - p_fobos) < 1e-12
        m_ftrl.update(p_ftrl, y, x)
        m_fobos.update(p_fobos, y, x)
        for wf, wo in zip(m_ftrl.get_weights(), m_fobos.get_weights(), strict=True):
            assert abs(wf - wo) < 1e-12


def test_origin_centered_rda_diverges_from_ftrl_proximal() -> None:
    """Origin-centered RDA accumulates z += g (no -sigma * w term), diverging from FTRL-Proximal."""
    m_rda = FollowTheRegularizedLeader(
        alpha=0.25, beta=1.0, l1=0.05, l2=0.5, features=2, reg_func="RDA", loss="squared"
    )
    m_prox = FollowTheRegularizedLeader(
        alpha=0.25, beta=1.0, l1=0.05, l2=0.5, features=2, reg_func="FTRL_PROXIMAL", loss="squared"
    )

    grad_sum = [0.0, 0.0]
    samples = [([1.0, 1.0], 2.0), ([1.0, -0.5], 1.5), ([0.8, 0.3], -1.0)]
    for x, y in samples:
        p_rda = m_rda.predict(x)
        err_rda = p_rda - y
        grad_sum[0] += err_rda * x[0]
        grad_sum[1] += err_rda * x[1]
        m_rda.update(p_rda, y, x)

        p_prox = m_prox.predict(x)
        m_prox.update(p_prox, y, x)

    assert m_rda.z == pytest.approx(grad_sum, abs=1e-14)
    assert any(
        abs(w_r - w_p) > 1e-4
        for w_r, w_p in zip(m_rda.get_weights(), m_prox.get_weights(), strict=True)
    )


def test_xiao_rda_exact_per_round_threshold_and_denominator() -> None:
    alpha, beta, l1, l2 = 0.5, 1.0, 0.3, 0.2
    model = FollowTheRegularizedLeader(
        alpha=alpha, beta=beta, l1=l1, l2=l2, features=2, reg_func="XIAO_RDA", loss="squared"
    )

    # Step 1: g = [-0.2, -1.0]; threshold = 1 * 0.3 = 0.3 -> coord 0 zeroed, coord 1 active
    model.update(0.0, 1.0, [0.2, 1.0])
    assert model.count == 1
    assert model.weight(0) == 0.0
    expected_w1 = -((-1.0 - (-1.0) * 0.3) / ((beta + math.sqrt(1.0)) / alpha + 1.0 * l2))
    assert model.weight(1) == pytest.approx(expected_w1, abs=1e-14)

    # Step 2: x = [0.0, 0.0] -> z unchanged, but t=2 increases threshold to 0.6 and denominator
    model.update(0.0, 0.0, [0.0, 0.0])
    assert model.count == 2
    assert model.weight(0) == 0.0
    expected_w1_t2 = -((-1.0 - (-1.0) * 0.6) / ((beta + math.sqrt(2.0)) / alpha + 2.0 * l2))
    assert model.weight(1) == pytest.approx(expected_w1_t2, abs=1e-14)


def test_l1_sparsity_and_bias_exemption() -> None:
    model = FollowTheRegularizedLeader(
        alpha=0.2,
        beta=1.0,
        l1=10.0,  # large L1 threshold
        l2=0.5,
        features=3,
        reg_func="FTRL_PROXIMAL",
        loss="squared",
        bias_index=0,
    )
    model.update(0.0, 1.0, [1.0, 1.0, -1.0])
    weights = model.get_weights()
    # Bias coordinate is exempt from L1/L2 shrinkage.
    assert weights[0] > 0.0
    # Non-bias coordinates with |z_i| = 1.0 <= 10.0 are shrunk to exact zero.
    assert weights[1] == 0.0
    assert weights[2] == 0.0


def test_multi_feature_scalar_sign_mixed_signs() -> None:
    """Regression test for old whole-list np.sign bug on multi-feature vectors."""
    model = FollowTheRegularizedLeader(
        alpha=0.5, beta=1.0, l1=0.05, l2=0.1, features=3, reg_func="FTRL_PROXIMAL", loss="squared"
    )
    model.update(0.0, 1.0, [1.0, -1.0, 0.0])
    w = model.get_weights()
    assert w[0] > 0.0
    assert w[1] < 0.0
    assert math.isclose(w[0], -w[1], abs_tol=1e-14)
    assert w[2] == 0.0


def test_logistic_target_validation_rejects_raw_continuous_returns() -> None:
    model = FollowTheRegularizedLeader(features=1, loss="logistic")
    p = model.predict([1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.update(p, -0.023, [1.0])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        model.update(p, 1.25, [1.0])

    # Valid probabilities/binary labels succeed.
    loss = model.update(p, 1.0, [1.0])
    assert loss == pytest.approx(-math.log(0.5), abs=1e-12)


def test_huber_gradient_clipping() -> None:
    delta = 0.05
    m_small = FollowTheRegularizedLeader(
        alpha=0.1,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        features=1,
        reg_func="RDA",
        loss="huber",
        huber_delta=delta,
    )
    m_huge = FollowTheRegularizedLeader(
        alpha=0.1,
        beta=1.0,
        l1=0.0,
        l2=0.0,
        features=1,
        reg_func="RDA",
        loss="huber",
        huber_delta=delta,
    )
    # Outlier target y = 10.0 vs y = 0.5 both exceed delta -> identical clipped gradient -delta.
    m_small.update(0.0, 0.5, [1.0])
    m_huge.update(0.0, 10.0, [1.0])
    assert m_small.z[0] == pytest.approx(-delta, abs=1e-15)
    assert m_huge.z[0] == pytest.approx(-delta, abs=1e-15)
    assert m_small.get_weights() == pytest.approx(m_huge.get_weights(), abs=1e-15)


@pytest.mark.parametrize("reg_func", ["FTRL_PROXIMAL", "RDA", "XIAO_RDA", "FOBOS"])
def test_sparse_and_dense_feature_parity(reg_func: str) -> None:
    m_dense = FollowTheRegularizedLeader(
        alpha=0.2, beta=1.0, l1=0.05, l2=0.2, features=5, reg_func=reg_func, loss="squared"
    )
    m_sparse = FollowTheRegularizedLeader(
        alpha=0.2, beta=1.0, l1=0.05, l2=0.2, features=5, reg_func=reg_func, loss="squared"
    )

    batches = [
        ([1.0, 0.0, -0.5, 0.0, 2.0], {0: 1.0, 2: -0.5, 4: 2.0}, 0.7),
        ([0.0, 1.5, 0.0, -1.0, 0.0], {1: 1.5, 3: -1.0}, -0.3),
        ([1.0, -0.4, 0.0, 0.0, 0.8], {0: 1.0, 1: -0.4, 4: 0.8}, 1.2),
    ]
    for dense_x, sparse_x, y in batches:
        pd = m_dense.predict(dense_x)
        ps = m_sparse.predict(sparse_x)
        assert pd == pytest.approx(ps, abs=1e-15)
        m_dense.update(pd, y, dense_x)
        m_sparse.update(ps, y, sparse_x)
        assert m_dense.get_weights() == pytest.approx(m_sparse.get_weights(), abs=1e-15)
