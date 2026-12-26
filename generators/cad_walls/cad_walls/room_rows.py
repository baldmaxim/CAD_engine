"""Строки экспликации и помещения листа для блока `rooms` (v1.38).

1. Раздача (`name_rooms`): у марки бывает несколько строк и несколько помещений; строки выбираются
   по площади, сначала — помещениям с контуром.
2. Строки без марки (`lost_rows`): помещение в экспликации есть, а марки на плане нет или движок её
   не прочитал. Без этого списка потерянный санузел ничем себя не выдаёт.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence

from cad_walls.params import Params
from cad_walls.room_marks import Label, RoomRow

R_DUPLICATE = "mark_duplicate"
# Слово в названии помещения, которому принадлежит кухонная зона.
KITCHEN = "кухн"

# Перебор строк при повторе марки: больше — берутся ближайшие по площади.
MAX_PERMUTED = 6

Choice = tuple[RoomRow | None, bool]


def _closest(areas: Sequence[float], rows: Sequence[RoomRow], tol: float) -> list[Choice]:
    """Строки помещениям с известной площадью, м²: наименьшая сумма расхождений."""

    def cost(area: float, row: RoomRow | None) -> float:
        return 0.0 if row is None else abs(area - row.area_m2)

    pool: list[RoomRow | None] = [*rows, *[None] * max(0, len(areas) - len(rows))]
    if len(pool) > MAX_PERMUTED:
        out: list[Choice] = []
        for area in areas:
            pick = min(pool, key=lambda r: (r is None, cost(area, r)))
            pool.remove(pick)
            out.append((pick, True))
        return out
    options = sorted(
        (
            (sum(cost(a, r) for a, r in zip(areas, chosen, strict=True)), n, chosen)
            for n, chosen in enumerate(itertools.permutations(pool, len(areas)))
        ),
        key=lambda o: (round(o[0], 6), o[1]),
    )
    best, _, chosen = options[0]
    rivals = [other for total, _, other in options[1:] if total - best <= tol]
    return [(row, any(other[n] != row for other in rivals)) for n, row in enumerate(chosen)]


def assign_rows(
    areas: Sequence[float | None], rows: Sequence[RoomRow], params: Params
) -> list[Choice]:
    """Строки экспликации помещениям с одной маркой по площади, м² (None — контура нет).

    Сначала строки получают помещения с контуром: берётся расклад с наименьшей суммой расхождений.
    Остаток по порядку достаётся маркам без контура — их площадь неизвестна и на выбор не влияет.
    Второе значение — сомнение: другой расклад не хуже в пределах допуска площади или строки на
    марку не хватило.
    """
    if not rows:
        return [(None, False)] * len(areas)
    closed = [i for i, area in enumerate(areas) if area is not None]
    found = _closest(
        [area for area in areas if area is not None], rows, params.num("room_area_check_m2")
    )
    out: list[Choice] = [(None, True)] * len(areas)
    left = list(rows)
    for i, (row, doubt) in zip(closed, found, strict=True):
        out[i] = (row, doubt or row is None)
        if row is not None:
            left.remove(row)
    opened = [i for i, area in enumerate(areas) if area is None]
    sure = len(set(left)) == 1 and len(left) >= len(opened) and not any(d for _, d in found)
    for i, row in zip(opened, left, strict=False):
        out[i] = (row, not sure)
    return out


def name_rooms(
    labels: Sequence[Label],
    area: Callable[[Label], float | None],
    rows: Sequence[RoomRow],
    params: Params,
) -> list[RoomRow]:
    """Маркам — строки экспликации; `area` — площадь замкнутого помещения марки, м². Возвращает
    строки, которым марки не досталось, в порядке экспликации."""
    groups: dict[str, list[Label]] = defaultdict(list)
    for label in labels:
        groups[label.mark].append(label)
    given: Counter[RoomRow] = Counter()
    for mark, group in groups.items():
        # две надписи одной марки в замкнутой грани — одно помещение, строка у него одна
        rooms: dict[tuple[bool, int], list[Label]] = defaultdict(list)
        for n, label in enumerate(group):
            closed = label.face is not None and area(label) is not None
            rooms[closed, label.face if closed and label.face is not None else n].append(label)
        areas = [area(same[0]) for same in rooms.values()]
        found = assign_rows(areas, [r for r in rows if r.mark == mark], params)
        for same, (row, doubt) in zip(rooms.values(), found, strict=True):
            for label in same:
                label.row = row
                if doubt:
                    label.reasons.append(R_DUPLICATE)
            if row is not None:
                given[row] += 1
    left: list[RoomRow] = []
    for row in rows:
        if given[row] > 0:
            given[row] -= 1
        else:
            left.append(row)
    return left


def _group(mark: str) -> str:
    """Квартира или блок марки: марка без номера помещения («3-2/» у «3-2/7»)."""
    return re.sub(r"\d+$", "", mark)


def lost_rows(
    left: Sequence[RoomRow], seen: Iterable[str], zones: Sequence[Label]
) -> tuple[list[RoomRow], int]:
    """Строки без марки, чьё помещение должно быть на этом виде, и число остальных.

    Экспликация бывает общей на несколько листов и видов, поэтому строка считается потерянной,
    только если на виде есть хотя бы одна марка (`seen`) той же квартиры или блока. Кухня без марки
    потерянной не считается, если в её квартире построена кухонная зона, не принадлежащая другой
    кухне.
    """
    here = {_group(mark) for mark in seen}
    spare = Counter(
        _group(z.mark) for z in zones if z.row is None or KITCHEN not in z.row.name.lower()
    )
    lost: list[RoomRow] = []
    for row in left:
        group = _group(row.mark)
        if group not in here:
            continue
        if KITCHEN in row.name.lower() and spare[group] > 0:
            spare[group] -= 1
            continue
        lost.append(row)
    return lost, sum(_group(row.mark) not in here for row in left)
