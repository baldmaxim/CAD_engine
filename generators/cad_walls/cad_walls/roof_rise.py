"""Подъём участков листа (v1.35): какие заливки, подписи и отметки относятся к участку кровли.

Сбой геометрии или линейной алгебры на одном участке — его подъём `failed`: площади листа от
подъёма не зависят и остаются.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from cad_walls.levels import Frame, _inter, _parts
from cad_walls.params import Params
from cad_walls.roof_lines import Strokes
from cad_walls.roof_planes import solve_rise
from cad_walls.roof_result import (
    REASON_COMPLEX,
    REASON_FAILED,
    REASON_NO_FACETS,
    REASON_RAMP,
    REASON_STEP,
    Rise,
    SlopeHint,
    no_rise,
)
from cad_walls.roof_steps import ALIEN, KIND_RAMP, Group, Split, Tip
from cad_walls.roof_system import TooComplexError
from cad_walls.roof_valleys import split_area

# Сбои расчёта на вырожденной геометрии; ошибки программы (типы, индексы) не прячутся.
FAILURES = (GEOSException, np.linalg.LinAlgError, ValueError)


@dataclass(frozen=True)
class Found:
    """Участок по заливкам: контур, номера заливок и группа."""

    poly: Polygon
    parts: list[int]
    group: Group


def _guarded(solve: Callable[[], Rise]) -> Rise:
    try:
        return solve()
    except TooComplexError:
        return no_rise(REASON_COMPLEX)
    except FAILURES:
        return no_rise(REASON_FAILED)


@dataclass(frozen=True)
class Sheet:
    """Данные листа в мм вида, общие для всех участков по заливкам."""

    facets: list[BaseGeometry]
    hints: list[SlopeHint]
    tips: list[Tip]
    split: Split
    p: Params

    def rise(self, area: Found) -> Rise:
        """Подъём участка по его заливкам, подписям и отметкам."""
        if area.group.kind == KIND_RAMP:
            return no_rise(REASON_RAMP)
        return _guarded(lambda: self._solve(area))

    def _solve(self, area: Found) -> Rise:
        pieces = [(i, q) for i in area.parts for q in _parts(_inter(self.facets[i], area.poly))]
        own, reach = set(area.group.facets), self.p.num("roof_slope_reach_mm")
        used, spare = [], []
        for tip, owners in zip(self.tips, self.split.tips, strict=True):
            if not tip.exact:
                continue
            if owners and not owners & own:
                # отметка соседнего участка сюда не относится, ничья — сверяется с поверхностью
                if owners == {ALIEN} and area.poly.covers(tip.point):
                    spare.append((tip.point, tip.value_mm))
            elif area.poly.distance(tip.point) <= reach:
                used.append((tip.point, tip.value_mm))
        out = solve_rise(
            area.poly,
            [q for _, q in pieces],
            [
                hint
                for hint, owner in zip(self.hints, self.split.labels, strict=True)
                if owner in own and area.poly.distance(hint.point) <= reach
            ],
            used,
            self.p,
            planes=[i for i, _ in pieces],
            spare=spare,
        )
        return out.with_reason(REASON_STEP) if area.group.torn else out

    def ramp_mm2(self, area: Found) -> float | None:
        """Площадь рампы по наклонной поверхности; кровля — None."""
        if area.group.kind != KIND_RAMP:
            return None
        plan = [(_inter(self.facets[i], area.poly).area, self.split.steep[i]) for i in area.parts]
        share = sum(a * math.hypot(1.0, v / 1000) for a, v in plan) / sum(a for a, _ in plan)
        return float(area.poly.area * share)


def line_rise(
    poly: Polygon,
    others: Sequence[Polygon],
    strokes: Strokes,
    frame: Frame,
    hints: Sequence[SlopeHint],
    tips: Sequence[Tip],
    p: Params,
) -> Rise:
    """Подъём участка по линиям; `hints` — его подписи, `others` — остальные участки листа."""

    def solve() -> Rise:
        cut = split_area(poly, strokes, frame, p)
        if not cut:
            return no_rise(REASON_NO_FACETS)
        reach = p.num("roof_slope_reach_mm")
        own = [
            (t.point, t.value_mm)
            for t in tips
            if t.exact
            and poly.distance(t.point) <= reach
            and (poly.covers(t.point) or not any(o.covers(t.point) for o in others))
        ]
        return solve_rise(poly, cut, hints, own, p, overlaid=False)

    return _guarded(solve)
