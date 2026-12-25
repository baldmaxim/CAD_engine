"""Подъём участка кровли (v1.35): что возвращает расчёт — статус, причины и числа."""

from __future__ import annotations

from dataclasses import dataclass, replace

from shapely.geometry import Point

RISE_OK = "ok"
RISE_PARTIAL = "partial"
RISE_MISSING = "missing"
REASON_NO_FACETS = "no_facets"
REASON_NO_DATA = "no_slopes"
REASON_RAMP = "ramp"
REASON_STEP = "step"
REASON_UNDETERMINED = "undetermined"
REASON_DIRECTION = "direction"
REASON_RESIDUAL = "residual"
REASON_ASSUMED = "assumed_levels"
REASON_AXIS_TEXT = "axis_by_text"
REASON_COMPLEX = "too_complex"
REASON_FAILED = "failed"
BASIS_MARKS = "marks"
BASIS_LABELS = "labels"
BASIS_MIXED = "mixed"


@dataclass(frozen=True)
class SlopeHint:
    """Подпись уклона: точка в мм вида, уклон в промилле, единичный вектор вдоль текста."""

    point: Point
    permille: int
    axis: tuple[float, float]


@dataclass(frozen=True)
class Rise:
    """Подъём участка; объём `None` — не определён, а не ноль."""

    status: str
    reason: str | None
    volume_mm3: int | None
    mean_mm: float | None
    max_mm: int | None
    residual_mm: int | None
    drains: int
    label_conflicts: int = 0
    basis: str | None = None

    def with_reason(self, reason: str) -> Rise:
        """Та же величина с замечанием: `ok` становится `partial`."""
        if self.status == RISE_MISSING:
            return self
        joined = reason if self.reason is None else f"{self.reason},{reason}"
        return replace(self, status=RISE_PARTIAL, reason=joined)

    def record(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "volume_mm3": self.volume_mm3,
            "mean_mm": self.mean_mm,
            "max_mm": self.max_mm,
            "residual_mm": self.residual_mm,
            "drains": self.drains,
            "label_conflicts": self.label_conflicts,
            "basis": self.basis,
        }


def no_rise(reason: str) -> Rise:
    return Rise(RISE_MISSING, reason, None, None, None, None, 0)
