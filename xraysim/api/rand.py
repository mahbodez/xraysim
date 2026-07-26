"""Declarative random distributions for batch sweeps (specification section 11.2).

Every distribution draws from an explicitly seeded generator, so a sweep is
**deterministic given its seed** -- which validation test V12 and section 11.2 both
require. Sampling is by ``(seed, index, parameter_name)``, not by advancing a shared
stream, so resuming a partially completed sweep reproduces exactly the same values for
the items it skipped.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from xraysim.core.units import deg_to_rad

__all__ = ["Choice", "Constant", "Distribution", "LogUniform", "Normal", "Seed", "Uniform"]


def _rng_for(seed: int, index: int, name: str) -> np.random.Generator:
    """Deterministic per-(sweep, item, parameter) generator.

    Hashing the parameter name into the seed means adding a new randomised parameter does
    not shift the values drawn for the existing ones -- so a sweep stays comparable to
    earlier runs of the same seed.
    """
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    name_seed = int.from_bytes(digest, "little")
    return np.random.default_rng(np.random.SeedSequence([seed, index, name_seed]))


@runtime_checkable
class Distribution(Protocol):
    """A sampleable parameter distribution."""

    def sample(self, seed: int, index: int, name: str) -> Any:
        """Draw the value for item ``index`` of a sweep with the given seed."""
        ...

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly description, recorded in the sweep manifest."""
        ...


def _convert(value: float, unit: str | None) -> float:
    """Apply the declared unit. Degrees are converted to radians (section 0.3)."""
    if unit in ("deg", "degrees"):
        return float(deg_to_rad(value))
    return float(value)


@dataclass
class Uniform:
    """Uniform on ``[low, high]``."""

    low: float
    high: float
    unit: str | None = None

    def sample(self, seed: int, index: int, name: str) -> float:
        """Draw a value."""
        rng = _rng_for(seed, index, name)
        return _convert(float(rng.uniform(self.low, self.high)), self.unit)

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {"kind": "uniform", "low": self.low, "high": self.high, "unit": self.unit}


@dataclass
class Normal:
    """Normal with the given mean and standard deviation, optionally truncated."""

    mean: float
    std: float
    unit: str | None = None
    clip: tuple[float, float] | None = None

    def sample(self, seed: int, index: int, name: str) -> float:
        """Draw a value."""
        rng = _rng_for(seed, index, name)
        value = float(rng.normal(self.mean, self.std))
        if self.clip is not None:
            value = float(np.clip(value, self.clip[0], self.clip[1]))
        return _convert(value, self.unit)

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {
            "kind": "normal", "mean": self.mean, "std": self.std,
            "unit": self.unit, "clip": list(self.clip) if self.clip else None,
        }


@dataclass
class LogUniform:
    """Log-uniform on ``[low, high]``.

    The right choice for quantities spanning decades, such as mAs: a linear uniform
    oversamples the high end and leaves the low-dose regime almost unsampled.
    """

    low: float
    high: float
    unit: str | None = None

    def sample(self, seed: int, index: int, name: str) -> float:
        """Draw a value."""
        if self.low <= 0:
            raise ValueError("LogUniform requires a positive lower bound")
        rng = _rng_for(seed, index, name)
        value = float(np.exp(rng.uniform(np.log(self.low), np.log(self.high))))
        return _convert(value, self.unit)

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {"kind": "loguniform", "low": self.low, "high": self.high, "unit": self.unit}


@dataclass
class Choice:
    """Uniform choice from a list, with optional weights."""

    options: list[Any]
    weights: list[float] | None = None

    def sample(self, seed: int, index: int, name: str) -> Any:
        """Draw a value."""
        rng = _rng_for(seed, index, name)
        p = None
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=np.float64)
            p = w / w.sum()
        return self.options[int(rng.choice(len(self.options), p=p))]

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {"kind": "choice", "options": list(self.options), "weights": self.weights}


@dataclass
class Seed:
    """A fresh integer seed per item -- for the detector noise seed."""

    low: int = 0
    high: int = 2**31 - 1

    def sample(self, seed: int, index: int, name: str) -> int:
        """Draw an integer seed."""
        rng = _rng_for(seed, index, name)
        return int(rng.integers(self.low, self.high))

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {"kind": "seed", "low": self.low, "high": self.high}


@dataclass
class Constant:
    """A fixed value; useful for overriding a template field without randomising it."""

    value: Any

    def sample(self, seed: int, index: int, name: str) -> Any:
        """Return the constant."""
        return self.value

    def to_dict(self) -> dict[str, Any]:
        """Manifest record."""
        return {"kind": "constant", "value": self.value}
