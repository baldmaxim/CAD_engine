"""Статус и сообщение блока `roof` (v1.35): что показать человеку о листе целиком."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from cad_walls.roof_result import BASIS_LABELS

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_MISSING = "missing"
STATUS_NOT_ROOF = "not_roof"


@dataclass(frozen=True)
class Tally:
    """Итог разбора листа: подписи уклона, промилле (все и вне участков), участки и отказы."""

    slopes: Sequence[int]
    unplaced: Sequence[int]
    steep: float
    roofs: int
    by_lines: int
    ramps: int
    rejected_ramps: int
    rejected_plain: int


def verdict(tally: Tally) -> tuple[str, str]:
    """Статус листа и сообщение; рампы на статус кровли не влияют."""
    lost = [v for v in tally.unplaced if v < tally.steep]
    only_ramps = all(v >= tally.steep for v in tally.slopes) and not tally.unplaced
    if tally.roofs and lost:
        status = STATUS_PARTIAL
        message = (
            f"подписей уклона вне найденных участков: {len(tally.unplaced)} из "
            f"{len(tally.slopes)} — часть кровли, возможно, не найдена"
        )
    elif tally.roofs:
        status = STATUS_OK
        message = f"участков кровли: {tally.roofs}, все подписи уклона лежат на них"
        if tally.unplaced:
            message += f", кроме подписей рамп ({len(tally.unplaced)})"
    elif tally.ramps and tally.slopes and only_ramps:
        status = STATUS_OK
        message = f"на листе только рампы: {tally.ramps}, кровли на нём нет"
        if tally.rejected_plain:
            message += f"; заливок без подписи уклона не учтено: {tally.rejected_plain}"
    else:
        status = STATUS_MISSING
        message = (
            "подписей уклона на листе не найдено: ни один залитый участок кровлей не признан"
            if not tally.slopes
            else "все участки с подписью уклона — рампы: кровля не определена"
            if (tally.ramps or tally.rejected_ramps) and not lost
            else "ни одна подпись уклона не легла на залитый участок: кровля не определена"
        )
    if tally.by_lines:
        message += (
            f"; контур участков ({tally.by_lines}) построен по линиям и требует проверки человеком"
        )
    return status, message


def conflicts_note(areas: Sequence[dict[str, object]]) -> str:
    """Предупреждение человеку: подписи уклона не сходятся с поверхностью участка."""
    by_marks = by_labels = 0
    for area in areas:
        rise = area["rise"]
        if isinstance(rise, dict) and rise["volume_mm3"] is not None:
            if rise["basis"] == BASIS_LABELS:
                by_labels += int(rise["label_conflicts"])
            else:
                by_marks += int(rise["label_conflicts"])
    note = ""
    if by_marks:
        note += (
            f"; подписей уклона, расходящихся с поверхностью участка: {by_marks} — "
            "подъём посчитан по отметкам, подписи проверьте"
        )
    if by_labels:
        note += (
            f"; подписей уклона, не сходящихся между собой: {by_labels} — "
            "подъём посчитан по подписям, отметок не хватает"
        )
    return note
