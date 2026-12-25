"""Записи участков блока `roof` в walls.json: принятый участок, отброшенный, пустой блок."""

from __future__ import annotations

from collections.abc import Sequence

from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from cad_walls.levels import _clusters, _ring
from cad_walls.params import Params
from cad_walls.roof_result import Rise
from cad_walls.roof_steps import KIND_RAMP, KIND_ROOF

SOURCE_FACETS = "facets"
SOURCE_LINES = "lines"
SOURCE_MIXED = "mixed"
# Почему участок признан кровлей: подпись уклона или сходящиеся скаты без подписи.
EVIDENCE_LABEL = "slope_label"
EVIDENCE_HIPPED = "hipped_facets"
# Часть признанной кровли по другую сторону ступени плиты: своей подписи у неё нет.
EVIDENCE_STEP = "step_part"


def _split_marks(values: Sequence[int], gap: float) -> tuple[list[int], list[int]]:
    """Знаки поверхности участка (самая многочисленная группа, поровну — верхняя) и остальные."""
    groups = _clusters(values, gap)
    if not groups:
        return [], []
    main = max(groups, key=lambda g: (len(g), g[0]))
    return main, [v for g in groups if g is not main for v in g]


def record(
    number: int,
    poly: Polygon,
    permille: Sequence[int],
    facets: int,
    source: str,
    marks: Sequence[tuple[Point, int]],
    rise: Rise,
    p: Params,
    ramp_mm2: float | None = None,
    evidence: str | None = None,
) -> dict[str, object]:
    """Участок в walls.json: общий для заливок и линий; `ramp_mm2` — поверхность рампы."""
    shape = orient(poly, 1.0)
    inner = [v for point, v in marks if poly.covers(point)]
    values, others = _split_marks(inner, p.num("level_cluster_gap_mm"))
    by_label = bool(permille) or source == SOURCE_LINES
    return {
        "id": f"r{number}",
        "area_mm2": round(poly.area),
        "perimeter_mm": round(shape.exterior.length),
        "holes_perimeter_mm": round(sum(h.length for h in shape.interiors)),
        "shell": _ring(shape.exterior.coords),
        "holes": [_ring(h.coords) for h in shape.interiors],
        "low_mm": min(values, default=None),
        "high_mm": max(values, default=None),
        "other_marks_mm": others,
        "evidence": EVIDENCE_LABEL if by_label else evidence or EVIDENCE_HIPPED,
        "slopes_permille": sorted(set(permille)),
        "facets": facets,
        "source": source,
        "kind": KIND_ROOF if ramp_mm2 is None else KIND_RAMP,
        "rise": rise.record(),
        "slope_area_mm2": round(poly.area if ramp_mm2 is None else ramp_mm2),
    }


def empty(status: str, message: str) -> dict[str, object]:
    """Блок `roof` без участков."""
    return {
        "status": status,
        "message": message,
        "source": None,
        "areas": [],
        "rejected": [],
        "slopes_total": 0,
        "slopes_unplaced": 0,
        "slopes_outside_view": 0,
        "area_mm2": 0,
        "ramps_area_mm2": 0,
    }


def reject(poly: Polygon, reason: str) -> dict[str, object]:
    shell = _ring(orient(poly, 1.0).exterior.coords)
    return {"area_mm2": round(poly.area), "reason": reason, "shell": shell}
