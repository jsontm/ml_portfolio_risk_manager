"""Canonical Follow-The-Regularized-Leader (FTRL) online linear learners.

Implements zero-initialized, multi-feature online convex optimization with pure
Python stdlib arithmetic (zero external runtime dependencies):

- ``FTRL_PROXIMAL`` (alias ``OPG``): McMahan et al. (2013), Algorithm 1.
- ``RDA``: Origin-centered AdaGrad Regularized Dual Averaging
  (Duchi et al. 2011; McMahan 2011 Table 1).
- ``XIAO_RDA``: Xiao (2010) Regularized Dual Averaging with ``t * l1`` threshold
  and ``(beta + sqrt(t)) / alpha + t * l2`` denominator.
- ``FOBOS`` (alias ``OPGD``): Duchi & Singer (2009) Forward-Backward Splitting
  with per-coordinate adaptive step size ``alpha / (beta + sqrt(n_i))``.
  Per McMahan (2011) Theorem 4, ``FOBOS`` and ``FTRL_PROXIMAL`` coincide
  identically when ``l1 == l2 == 0``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

FeatureInput = Sequence[float] | Mapping[int, float] | None

_REG_FUNC_ALIASES: dict[str, str] = {
    "FTRL_PROXIMAL": "FTRL_PROXIMAL",
    "OPG": "FTRL_PROXIMAL",
    "RDA": "RDA",
    "XIAO_RDA": "XIAO_RDA",
    "FOBOS": "FOBOS",
    "OPGD": "FOBOS",
}
_VALID_LOSSES = frozenset({"logistic", "squared", "huber"})
_SIGMOID_CLIP = 50.0


def _sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _sigmoid(score: float) -> float:
    clipped = max(-_SIGMOID_CLIP, min(_SIGMOID_CLIP, score))
    if clipped >= 0.0:
        exp_neg = math.exp(-clipped)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(clipped)
    return exp_pos / (1.0 + exp_pos)


class FollowTheRegularizedLeader:
    """Multi-feature online linear learner supporting FTRL-Proximal, RDA, Xiao-RDA, and FOBOS."""

    def __init__(
        self,
        alpha: float = 0.05,
        beta: float = 1.0,
        l1: float = 1.0,
        l2: float = 1.0,
        features: int = 1,
        reg_func: str = "FTRL_PROXIMAL",
        indices: Sequence[int] | None = None,
        *,
        loss: str = "logistic",
        huber_delta: float = 1.0,
        bias_index: int | None = None,
    ) -> None:
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"alpha must be finite and > 0, got {alpha!r}.")
        if not math.isfinite(beta) or beta < 0.0:
            raise ValueError(f"beta must be finite and >= 0, got {beta!r}.")
        if not math.isfinite(l1) or l1 < 0.0:
            raise ValueError(f"l1 must be finite and >= 0, got {l1!r}.")
        if not math.isfinite(l2) or l2 < 0.0:
            raise ValueError(f"l2 must be finite and >= 0, got {l2!r}.")
        if features < 1:
            raise ValueError(f"features must be >= 1, got {features!r}.")
        if not math.isfinite(huber_delta) or huber_delta <= 0.0:
            raise ValueError(f"huber_delta must be finite and > 0, got {huber_delta!r}.")

        canonical_reg = _REG_FUNC_ALIASES.get(reg_func.strip().upper())
        if canonical_reg is None:
            valid_modes = sorted(_REG_FUNC_ALIASES.keys())
            raise ValueError(f"Unsupported reg_func {reg_func!r}; expected one of {valid_modes}.")

        canonical_loss = loss.strip().lower()
        if canonical_loss not in _VALID_LOSSES:
            raise ValueError(
                f"Unsupported loss {loss!r}; expected one of {sorted(_VALID_LOSSES)}."
            )

        if bias_index is not None and not (0 <= bias_index < features):
            raise ValueError(
                f"bias_index must be in [0, {features - 1}], got {bias_index!r}."
            )

        if indices is None:
            deduped_indices = list(range(features))
        else:
            deduped_indices = list(dict.fromkeys(int(idx) for idx in indices))
            if not deduped_indices:
                raise ValueError("indices must not be empty when explicitly provided.")
            for idx in deduped_indices:
                if not (0 <= idx < features):
                    raise IndexError(f"Feature index {idx} out of bounds for features={features}.")

        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.l1: float = float(l1)
        self.l2: float = float(l2)
        self.features: int = int(features)
        self.reg_func: str = canonical_reg
        self.loss: str = canonical_loss
        self.huber_delta: float = float(huber_delta)
        self.bias_index: int | None = bias_index
        self.indices: list[int] = deduped_indices

        self.count: int = 0
        self.z: list[float] = [0.0] * self.features
        self.n: list[float] = [0.0] * self.features
        self._w: list[float] = [0.0] * self.features
        self.weights: dict[int, float] = {idx: 0.0 for idx in range(self.features)}

    @property
    def temp_weights(self) -> list[float]:
        """Backwards-compatible alias for dual accumulator ``z``."""
        return self.z

    @property
    def sum_of_gradients_squared(self) -> list[float]:
        """Backwards-compatible alias for squared-gradient accumulator ``n``."""
        return self.n

    def _is_bias(self, index: int) -> bool:
        return self.bias_index is not None and index == self.bias_index

    def _compute_weight(self, index: int) -> float:
        if self.reg_func == "FOBOS":
            return self._w[index]

        z_i = self.z[index]
        if self.reg_func in {"FTRL_PROXIMAL", "RDA"}:
            n_i = self.n[index]
            base_denom = (self.beta + math.sqrt(n_i)) / self.alpha
            if self._is_bias(index):
                return 0.0 if base_denom == 0.0 else -z_i / base_denom
            if abs(z_i) <= self.l1:
                return 0.0
            denom = base_denom + self.l2
            if denom == 0.0:
                return 0.0
            return -((z_i - _sign(z_i) * self.l1) / denom)

        # XIAO_RDA: Xiao (2010)
        if self.count == 0:
            return 0.0
        t_float = float(self.count)
        base_denom = (self.beta + math.sqrt(t_float)) / self.alpha
        if self._is_bias(index):
            return 0.0 if base_denom == 0.0 else -z_i / base_denom
        threshold = t_float * self.l1
        if abs(z_i) <= threshold:
            return 0.0
        denom = base_denom + t_float * self.l2
        if denom == 0.0:
            return 0.0
        return -((z_i - _sign(z_i) * threshold) / denom)

    def _normalize_features(self, x: FeatureInput) -> list[tuple[int, float]]:
        if x is None:
            return [(idx, 1.0) for idx in self.indices]

        active: list[tuple[int, float]] = []
        if isinstance(x, Mapping):
            for idx, raw_val in x.items():
                if not (0 <= idx < self.features):
                    raise IndexError(
                        f"Feature index {idx} out of bounds for features={self.features}."
                    )
                val = float(raw_val)
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite feature value at index {idx}: {raw_val!r}.")
                if val != 0.0:
                    active.append((idx, val))
            return active

        if len(x) != self.features:
            raise ValueError(
                f"Expected feature vector of length {self.features}, got {len(x)}."
            )
        for idx, raw_val in enumerate(x):
            val = float(raw_val)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite feature value at index {idx}: {raw_val!r}.")
            if val != 0.0:
                active.append((idx, val))
        return active

    def weight(self, index: int) -> float:
        """Return current primal weight ``w[index]``."""
        if not (0 <= index < self.features):
            raise IndexError(f"Feature index {index} out of bounds for features={self.features}.")
        w_i = self._compute_weight(index)
        self._w[index] = w_i
        self.weights[index] = w_i
        return w_i

    def get_weights(self) -> list[float]:
        """Return dense copy of current primal weights ``[w_0, ..., w_{d-1}]``."""
        return [self.weight(idx) for idx in range(self.features)]

    def linear_score(self, x: FeatureInput = None) -> float:
        """Compute inner product ``w^T x`` using current weights."""
        active = self._normalize_features(x)
        score = 0.0
        for idx, x_i in active:
            w_i = self._compute_weight(idx)
            self._w[idx] = w_i
            self.weights[idx] = w_i
            score += w_i * x_i
        return score

    def predict(self, x: FeatureInput = None) -> float:
        """Predict probability (logistic) or real-valued response (squared/huber)."""
        score = self.linear_score(x)
        if self.loss == "logistic":
            return _sigmoid(score)
        return score

    def _loss_and_derivative(self, prediction: float, target: float) -> tuple[float, float]:
        if not math.isfinite(prediction):
            raise ValueError(f"prediction must be finite, got {prediction!r}.")
        if not math.isfinite(target):
            raise ValueError(f"target must be finite, got {target!r}.")

        if self.loss == "logistic":
            if not (0.0 <= target <= 1.0):
                raise ValueError(
                    f"Logistic loss requires target in [0, 1], got {target!r}. "
                    "Binarize continuous returns or use loss='squared'/'huber'."
                )
            loss_val = self.log_loss(target, prediction)
            return loss_val, prediction - target

        err = prediction - target
        if self.loss == "squared":
            return 0.5 * err * err, err

        # Huber loss
        abs_err = abs(err)
        delta = self.huber_delta
        if abs_err <= delta:
            return 0.5 * err * err, err
        return delta * (abs_err - 0.5 * delta), _sign(err) * delta

    def update(self, prediction: float, target: float, x: FeatureInput = None) -> float:
        """Apply one online update step and return the incurred scalar loss."""
        loss_val, d_loss_ds = self._loss_and_derivative(float(prediction), float(target))
        active = self._normalize_features(x)

        pre_weights = [self._compute_weight(idx) for idx, _ in active]
        self.count += 1

        if self.reg_func == "FTRL_PROXIMAL":
            for (idx, x_i), w_i in zip(active, pre_weights, strict=True):
                g_i = d_loss_ds * x_i
                n_old = self.n[idx]
                n_new = n_old + g_i * g_i
                sigma = (math.sqrt(n_new) - math.sqrt(n_old)) / self.alpha
                self.z[idx] += g_i - sigma * w_i
                self.n[idx] = n_new
                w_new = self._compute_weight(idx)
                self._w[idx] = w_new
                self.weights[idx] = w_new
        elif self.reg_func == "RDA":
            for idx, x_i in active:
                g_i = d_loss_ds * x_i
                self.z[idx] += g_i
                self.n[idx] += g_i * g_i
                w_new = self._compute_weight(idx)
                self._w[idx] = w_new
                self.weights[idx] = w_new
        elif self.reg_func == "XIAO_RDA":
            for idx, x_i in active:
                g_i = d_loss_ds * x_i
                self.z[idx] += g_i
                self.n[idx] += g_i * g_i
            for idx in range(self.features):
                if self.z[idx] != 0.0 or self._w[idx] != 0.0:
                    w_new = self._compute_weight(idx)
                    self._w[idx] = w_new
                    self.weights[idx] = w_new
        else:
            # FOBOS / OPGD (Duchi & Singer 2009)
            for (idx, x_i), w_i in zip(active, pre_weights, strict=True):
                g_i = d_loss_ds * x_i
                n_new = self.n[idx] + g_i * g_i
                self.n[idx] = n_new
                denom = self.beta + math.sqrt(n_new)
                eta_i = 0.0 if denom == 0.0 else self.alpha / denom
                w_half = w_i - eta_i * g_i
                if self._is_bias(idx):
                    w_new = w_half
                else:
                    l1_step = eta_i * self.l1
                    if abs(w_half) <= l1_step:
                        w_new = 0.0
                    else:
                        w_new = (w_half - _sign(w_half) * l1_step) / (1.0 + eta_i * self.l2)
                self._w[idx] = w_new
                self.weights[idx] = w_new

        return loss_val

    @staticmethod
    def log_loss(true_label: float, predicted: float, eps: float = 1e-15) -> float:
        """Compute binary cross-entropy loss for ``true_label`` in ``[0, 1]``."""
        if not math.isfinite(true_label) or not (0.0 <= true_label <= 1.0):
            raise ValueError(f"true_label must be in [0, 1], got {true_label!r}.")
        if not math.isfinite(predicted):
            raise ValueError(f"predicted probability must be finite, got {predicted!r}.")
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps!r}.")
        p = min(max(float(predicted), eps), 1.0 - eps)
        return -(true_label * math.log(p) + (1.0 - true_label) * math.log(1.0 - p))
