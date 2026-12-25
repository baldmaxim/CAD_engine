"""Система условий на плоскости скатов (v1.35): наименьшие квадраты в миллиметрах высоты.

Плоскость ската — высота в его середине и подъём по осям на половине размаха: все неизвестные в мм,
условия делятся на свою точность. Условие, известное до знака (подпись уклона), входит с множителем
±1, общим для подписей одного ската. Знаки выбирает `roof_signs`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from shapely.geometry.base import BaseGeometry

from cad_walls.roof_surface import Plane

Vec = tuple[float, float]
Array = npt.NDArray[np.float64]

JOIN = "join"
MARK = "mark"
LEVEL = "level"
DRAIN = "drain"
AXIS = "axis"
LABEL = "label"
# Направления, не закреплённые условиями: разброс высоты, мм.
FREE_MM = 1e6
# Сингулярное число меньше этой доли наибольшего — направление свободно.
RANK = 1e-9
# Стольким новым условиям ковариация поправляется по одному, большему числу — разложением заново.
UPDATE_ROWS = 24


class TooComplexError(Exception):
    """Участок больше предела расчёта: причина `too_complex`, а не догадка."""


@dataclass(frozen=True)
class Row:
    """Условие: высота ската `a` в точке `at` (или подъём вдоль `gradient`) минус `minus` = value.

    `sign` — номер подписи: значение умножается на её неизвестный знак.
    """

    kind: str
    sigma: float
    at: Vec
    a: int
    minus: tuple[Vec, int] | None = None
    gradient: Vec | None = None
    value: float = 0.0
    sign: int | None = None


@dataclass(frozen=True)
class Fit:
    """Решение, линейное по знакам: столбец на подпись и последний — постоянные условия."""

    planes_of: Array
    errors: Array
    quad: Array
    sigma: Array
    rounded: npt.NDArray[np.bool_]
    system: System
    level: float

    def misses(self, signs: Array, rows: npt.NDArray[np.bool_] | None = None) -> Array:
        """Невязка условий, мм; у подписи — сверх её округления. `signs` — столбцы вариантов."""
        some = np.ones(len(self.sigma), dtype=np.bool_) if rows is None else rows
        sigma, rounded = self.sigma[some], self.rounded[some]
        if signs.ndim == 2:
            sigma, rounded = sigma[:, None], rounded[:, None]
        out = np.abs(self.errors[some] @ signs) * sigma
        return np.where(rounded, np.maximum(out - sigma, 0.0), out)

    def planes(self, signs: Array) -> dict[int, Plane]:
        answer = self.planes_of @ signs
        out: dict[int, Plane] = {}
        for key, n in self.system.slot.items():
            (u, v, w), r = answer[3 * n : 3 * n + 3], self.system.radius[n]
            cx, cy = self.system.centre[n]
            gx, gy = float(u) / r, float(v) / r
            out[key] = Plane(key, gx, gy, float(w) + self.level - gx * cx - gy * cy)
        return out


class System:
    def __init__(self, geoms: Sequence[BaseGeometry], keys: Sequence[int]) -> None:
        self.slot = {k: n for n, k in enumerate(keys)}
        self.geoms = list(geoms)
        self.centre: list[Vec] = []
        self.radius: list[float] = []
        for g in geoms:
            x0, y0, x1, y1 = g.bounds
            self.centre.append((g.centroid.x, g.centroid.y))
            self.radius.append(max(math.hypot(x1 - x0, y1 - y0) / 2, 1.0))
        self.rows: list[Row] = []
        self._cov: Array | None = None
        self._counted = 0
        hulls = [_hull(g) for g in geoms]
        self._corner_of = np.repeat(np.arange(len(hulls)), [len(h) for h in hulls])
        self._corners = np.array(
            [self._height(k, q) for k, hull in zip(keys, hulls, strict=True) for q in hull]
        )
        self._middles = np.array(
            [self._height(k, c) for k, c in zip(keys, self.centre, strict=True)]
        )

    def add(self, row: Row) -> None:
        self.rows.append(row)

    def extent(self, key: int) -> float:
        """Размах ската, мм."""
        return 2 * self.radius[self.slot[key]]

    def _height(self, key: int, at: Vec) -> Array:
        n = self.slot[key]
        out = np.zeros(3 * len(self.geoms))
        r, (cx, cy) = self.radius[n], self.centre[n]
        out[3 * n : 3 * n + 3] = ((at[0] - cx) / r, (at[1] - cy) / r, 1.0)
        return out

    def _coefficients(self, row: Row) -> Array:
        if row.gradient is not None:
            out = np.zeros(3 * len(self.geoms))
            n = 3 * self.slot[row.a]
            # подъём на размахе ската: 2R · g, где g = (u, v) / R
            out[n : n + 2] = (2 * row.gradient[0], 2 * row.gradient[1])
            return out
        out = self._height(row.a, row.at)
        return out if row.minus is None else out - self._height(row.minus[1], row.minus[0])

    def _matrix(self) -> Array:
        if not self.rows:
            return np.zeros((1, 3 * len(self.geoms)))
        return np.array([self._coefficients(r) / r.sigma for r in self.rows])

    def _covariance(self) -> Array:
        """Разброс высот при заданных условиях; свободному направлению — `FREE_MM`."""
        fresh = self.rows[self._counted :]
        if self._cov is None or len(fresh) > UPDATE_ROWS:
            matrix, size = self._matrix(), 3 * len(self.geoms)
            if len(matrix) < size:
                matrix = np.vstack([matrix, np.zeros((size - len(matrix), size))])
            _, s, vt = np.linalg.svd(matrix, full_matrices=False)
            fixed = s > RANK * max(float(s.max(initial=0.0)), 1.0)
            spread = np.where(fixed, np.minimum(1.0 / np.where(fixed, s, 1.0), FREE_MM), FREE_MM)
            half = vt * spread[:, None]
            self._cov = half.T @ half
        else:
            for row in fresh:
                step = self._coefficients(row) / row.sigma
                moved = self._cov @ step
                self._cov -= np.outer(moved, moved) / (float(step @ moved) + 1.0)
        self._counted = len(self.rows)
        return self._cov

    def known(self, limit: float) -> frozenset[int]:
        """Наибольшая по площади группа скатов, чьи высоты относительно друг друга определены."""
        cov = self._covariance()
        corners, middles = self._corners @ cov, self._middles @ cov
        own = np.einsum("ij,ij->i", corners, self._corners)
        base = np.einsum("ij,ij->i", middles, self._middles)
        spread = own[:, None] + base[None] - 2 * corners @ self._middles.T
        worst = np.zeros((len(self.geoms), len(self.geoms)))
        np.maximum.at(worst, self._corner_of, spread)
        near = worst <= limit**2
        sizes = np.where(near.diagonal(), np.array([g.area for g in self.geoms]) @ near, 0.0)
        best = int(np.argmax(np.round(sizes)))
        if sizes[best] <= 0:
            return frozenset()
        return frozenset(k for k, n in self.slot.items() if near[n, best])

    def solve(self, signs: int) -> Fit:
        """Решение наименьших квадратов для `signs` подписей с неизвестным знаком."""
        matrix = self._matrix()
        fixed = [r.value for r in self.rows if r.kind == MARK]
        level = sum(fixed) / len(fixed) if fixed else 0.0
        right = np.zeros((len(matrix), signs + 1))
        for i, r in enumerate(self.rows):
            value = r.value - level if r.kind == MARK else r.value
            right[i, signs if r.sign is None else r.sign] = value / r.sigma
        answers = np.linalg.lstsq(matrix, right, rcond=RANK)[0]
        errors = matrix @ answers - right
        return Fit(
            answers,
            errors,
            errors.T @ errors,
            np.array([r.sigma for r in self.rows] or [1.0]),
            np.array([r.kind in (AXIS, LABEL) for r in self.rows] or [False]),
            self,
            level,
        )


def _hull(geom: BaseGeometry) -> list[tuple[float, float]]:
    return [(c[0], c[1]) for c in geom.convex_hull.exterior.coords[:-1]]
