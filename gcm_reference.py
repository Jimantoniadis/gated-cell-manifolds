"""Gated Cell Manifold (GCM) miniature for teaching and local demos.

The implementation is intentionally small and self-contained. It does not
load or depend on an upstream model or dataset.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp
from typing import Callable, Iterable, Sequence

Vector = Sequence[float]


@dataclass(frozen=True)
class Example:
    concept: str
    address: tuple[float, ...]
    target: float


@dataclass(frozen=True)
class Gate:
    concept: str
    center: tuple[float, ...]
    weight: float


def distance2(a: Vector, b: Vector) -> float:
    if len(a) != len(b):
        raise ValueError("address dimensions must match")
    return sum((x - y) ** 2 for x, y in zip(a, b))


def gaussian(a: Vector, b: Vector, sigma: float) -> float:
    return exp(-0.5 * distance2(a, b) / (sigma * sigma))


class GatedCellManifold:
    """Frozen base plus frozen, locally active Gaussian correction gates.

    Fitting adds a zero-start gate and sets only its coefficient to the
    current target minus the unadjusted base response. Existing gate weights
    never change. Gate contributions are exactly zero beyond `radius`.
    """

    def __init__(self, base: Callable[[Vector], float], sigma: float = 0.5,
                 radius: float = 1.0):
        if sigma <= 0 or radius <= 0:
            raise ValueError("sigma and radius must be positive")
        self.base = base
        self.sigma = sigma
        self.radius = radius
        self._gates: list[Gate] = []
        self._dimension: int | None = None

    @property
    def gates(self) -> tuple[Gate, ...]:
        return tuple(self._gates)

    @property
    def centers(self) -> tuple[tuple[float, ...], ...]:
        return tuple(g.center for g in self._gates)

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(g.weight for g in self._gates)

    def _check(self, address: Vector) -> None:
        if not address:
            raise ValueError("address cannot be empty")
        if self._dimension is not None and len(address) != self._dimension:
            raise ValueError("address dimensions must match fitted model")

    def encode(self, address: Vector) -> tuple[float, ...]:
        """Per-query code: Gaussian activation, hard-zero outside each radius."""
        self._check(address)
        return tuple(gaussian(address, g.center, self.sigma)
                     if distance2(address, g.center) <= self.radius ** 2 else 0.0
                     for g in self._gates)

    def correction(self, address: Vector) -> float:
        return sum(a * g.weight for a, g in zip(self.encode(address), self._gates))

    def predict(self, address: Vector) -> float:
        self._check(address)
        return float(self.base(address)) + self.correction(address)

    def fit_one(self, example: Example) -> float:
        """Fit a fresh zero-start gate to residual versus the frozen base alone."""
        self._check(example.address)
        if self._dimension is None:
            self._dimension = len(example.address)
        gate_weight = 0.0
        residual = example.target - float(self.base(example.address))
        gate_weight += residual  # one explicit zero-start fit step
        self._gates.append(Gate(example.concept, tuple(example.address), gate_weight))
        return residual

    def fit(self, examples: Iterable[Example]) -> None:
        for example in examples:
            self.fit_one(example)

    def withdraw(self, concept: str) -> None:
        """Remove a concept's gates; remaining gates and coefficients are untouched."""
        self._gates = [g for g in self._gates if g.concept != concept]
        if not self._gates:
            self._dimension = None


class CompiledRBF:
    """Direct Gaussian function compiled from gate-function center values.

    Inference has only centers/coefficients and the same hard radius rule; it
    does not hold or evaluate individual correction gates.
    """

    def __init__(self, centers: Sequence[tuple[float, ...]], coefficients: Sequence[float],
                 sigma: float, radius: float):
        self.centers = tuple(tuple(c) for c in centers)
        self.coefficients = tuple(float(x) for x in coefficients)
        self.sigma = sigma
        self.radius = radius

    @classmethod
    def compile(cls, model: GatedCellManifold, ridge: float = 1e-10) -> "CompiledRBF":
        if not model.gates:
            raise ValueError("cannot compile an empty gate set")
        centers = list(model.centers)
        # A one-hot code at each pole selects that gate's own frozen response.
        # This avoids training the compiler on raw examples or mixed outputs.
        values = list(model.weights)
        matrix = [[_kernel(a, b, model.sigma, model.radius) +
                   (ridge if i == j else 0.0) for j, b in enumerate(centers)]
                  for i, a in enumerate(centers)]
        return cls(centers, _solve(matrix, values), model.sigma, model.radius)

    def predict(self, address: Vector) -> float:
        if not self.centers or len(address) != len(self.centers[0]):
            raise ValueError("address dimensions must match compiled function")
        return sum(_kernel(address, c, self.sigma, self.radius) * w
                   for c, w in zip(self.centers, self.coefficients))


def _kernel(a: Vector, b: Vector, sigma: float, radius: float) -> float:
    return gaussian(a, b, sigma) if distance2(a, b) <= radius * radius else 0.0


def _solve(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (tiny systems only)."""
    n = len(rhs)
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-14:
            raise ValueError("singular RBF system; increase ridge or separate addresses")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [v / scale for v in aug[col]]
        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            aug[row] = [x - factor * y for x, y in zip(aug[row], aug[col])]
    return [aug[i][-1] for i in range(n)]
