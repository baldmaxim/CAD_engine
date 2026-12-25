"""Куда течёт вода (v1.35): знаки подписей уклона по независимым чашам.

Подпись задаёт величину уклона, но не сторону. Подписи скатов одной чаши связаны попарно: при
разных знаках скаты не сходятся на общей ендове. Такие пары объединяются, и перебираются уже чаши,
а не все сочетания подписей участка; несвязанные группы чаш — каждая отдельно. Выигрывает вариант
с большим числом воронок, при равенстве — с меньшим числом вершин, затем — с ендовами вместо
водоразделов между полосами, затем — с меньшей суммой квадратов невязок. Стоимости округляются,
порядок вариантов постоянный: результат не зависит от порядка скатов. Знак «+» у подписи —
подъём от воронки к горизонтальной стороне ската; с него перебор и начинается.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from cad_walls.roof_system import Fit, TooComplexError

Array = npt.NDArray[np.float64]

# Знаки связаны, если смена одного меняет стоимость другого заметнее (в квадратах точности).
COUPLED = 1e-2
# Пара связана, если при другом взаимном знаке стоимость больше этой и вчетверо больше прежней.
TIED = 225.0
TIED_RATIO = 4.0
# Полный перебор группы — до стольких чаш; больше — расчёт не делается.
MAX_GROUP = 14
# Сколько лучших вариантов группы сравнивается и сколько поверхностей строится на участок.
MAX_OPTIONS = 32
MAX_SURFACES = 3000
# Проходов по группам: воронка группы может зависеть от соседней.
MAX_SWEEPS = 3
# Варианты неразличимы: относительная разница объёма, при которой направление уже неважно.
SAME_VOLUME = 0.01
# Условие относится к группе, если её подписи меняют его невязку, доля точности.
TOUCHED = 1e-3


class Outcome(Protocol):
    """Построенная поверхность: чем больше `score`, тем вернее сток внутрь участка."""

    @property
    def score(self) -> tuple[int, int, int]: ...

    @property
    def volume(self) -> float: ...


@dataclass(frozen=True)
class _Option:
    signs: tuple[float, ...]
    cost: float
    residual: float


@dataclass(frozen=True)
class Choice:
    """Знаки участка. `clear` — направление однозначно; `guessed` — подписи (номера), чей знак
    условия не определяют: сток внутрь участка принят."""

    signs: tuple[float, ...]
    clear: bool
    guessed: tuple[int, ...]


def _ties(quad: Array) -> Array:
    """Столбец на чашу: подписи (строки) с их взаимными знаками. Последняя строка и последний
    столбец — постоянные условия: подпись, связанная с ними, знака не меняет.

    Цена разных знаков пары — наименьшая при любых значениях остальных подписей: связь,
    найденная для пары, верна и для всего участка.
    """
    size = len(quad)
    # уклон остальных подписей свободен (с ничтожным удержанием у нуля)
    held = np.linalg.inv(quad + 1e-6 * np.eye(size))
    own = held.diagonal()
    scale = np.outer(own, own) - held**2
    same = (own[:, None] + own[None] - 2 * held) / np.where(scale > 0, scale, np.inf)
    other = (own[:, None] + own[None] + 2 * held) / np.where(scale > 0, scale, np.inf)
    low, high = np.minimum(same, other), np.maximum(same, other)
    tied = np.triu((high > TIED) & (high > TIED_RATIO * low), 1)
    pairs = [(int(i), int(j)) for i, j in np.argwhere(tied)]
    pairs.sort(key=lambda q: (-round(float(high[q] - low[q])), q))
    bowl, turn = list(range(size)), np.ones(size)
    for i, j in pairs:
        if bowl[i] != bowl[j]:
            sign = turn[i] * turn[j] * (1.0 if same[i, j] < other[i, j] else -1.0)
            for n in [n for n in range(size) if bowl[n] == bowl[j]]:
                bowl[n], turn[n] = bowl[i], turn[n] * sign
    turn *= turn[-1]
    order = [*sorted(set(bowl) - {bowl[-1]}), bowl[-1]]
    out = np.zeros((size, len(order)))
    for n in range(size):
        out[n, order.index(bowl[n])] = turn[n]
    return out


def _groups(quad: Array) -> list[list[int]]:
    """Чаши, связанные условиями: части графа, где заметен смешанный член стоимости."""
    count = len(quad) - 1
    linked = np.abs(quad[:count, :count]) > COUPLED
    left = set(range(count))
    out: list[list[int]] = []
    while left:
        found = [min(left)]
        for i in found:
            found += [j for j in sorted(left) if linked[i, j] and j not in found]
        left -= set(found)
        out.append(sorted(found))
    return out


def _options(
    fit: Fit, ties: Array, quad: Array, group: list[int], limit: float
) -> tuple[list[_Option], bool]:
    """Варианты группы без заметной невязки, от дешёвых к дорогим, и все ли они вошли."""
    if len(group) > MAX_GROUP:
        raise TooComplexError(f"связанных чаш: {len(group)}")
    flips = np.array(list(itertools.product((1.0, -1.0), repeat=len(group))))
    inner = quad[np.ix_(group, group)]
    # постоянные условия связаны со знаком линейно; остальные группы — нет
    cost = np.einsum("ij,jk,ik->i", flips, inner, flips) + 2 * flips @ quad[group, -1]
    cost = np.round(cost - cost.min(), 3)
    rows = np.abs(fit.errors @ ties[:, group]).max(axis=1) > TOUCHED
    trial = np.zeros((len(quad), len(flips)))
    trial[group], trial[-1] = flips.T, 1.0
    residual = fit.misses(ties @ trial, rows).max(axis=0, initial=0.0)
    ranked = np.argsort(cost, kind="stable")
    good = [i for i in ranked if residual[i] <= max(limit, residual[ranked[0]] * 1.05)]
    out = [
        _Option(tuple(flips[i].tolist()), float(cost[i]), float(residual[i]))
        for i in good[:MAX_OPTIONS]
    ]
    return out, len(good) <= MAX_OPTIONS


def choose(
    fit: Fit, build: Callable[[tuple[float, ...]], Outcome], limit: float, join: float
) -> Choice:
    """Знаки подписей; `build` строит поверхность по знакам, `limit` — допустимая невязка, мм."""
    ties = _ties(fit.quad)
    quad = ties.T @ fit.quad @ ties
    groups = _groups(quad)
    now = np.ones(len(quad))

    def signs() -> tuple[float, ...]:
        return tuple((ties @ now).tolist())

    found = [_options(fit, ties, quad, g, limit) for g in groups]
    whole = all(complete for _, complete in found)
    weight = ties[:-1].sum(axis=0)
    for group, (options, _) in zip(groups, found, strict=True):
        # начало — подъём к наружным сторонам: из сетки перевёрнутых чаш по одной не выйти
        now[group] = max(options, key=lambda q: float(weight[group] @ np.array(q.signs))).signs
    if MAX_SWEEPS * sum(len(options) for options, _ in found) > MAX_SURFACES:
        raise TooComplexError("слишком много вариантов направления стока")
    clear, guessed = True, set[int]()
    for _ in range(MAX_SWEEPS):
        before = signs()
        clear, guessed = True, set()
        for group, (options, _) in zip(groups, found, strict=True):
            if len(options) < 2:
                continue
            tried: list[tuple[_Option, Outcome]] = []
            for option in options:
                now[group] = option.signs
                tried.append((option, build(signs())))
            top = max(shape.score for _, shape in tried)
            first, shape = next(item for item in tried if item[1].score == top)
            now[group] = first.signs
            allowed = SAME_VOLUME * max(shape.volume, 1.0) / len(groups)
            for option, other in tried:
                same = option.residual <= first.residual + join
                if same and abs(other.volume - shape.volume) > allowed:
                    guessed.update(group)
                    clear = clear and other.score < top
        if signs() == before:
            break
    labels = [n for n in range(len(ties) - 1) if any(ties[n, g] for g in guessed)]
    return Choice(signs(), clear and whole, tuple(labels))
