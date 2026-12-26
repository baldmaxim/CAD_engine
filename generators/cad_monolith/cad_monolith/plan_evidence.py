"""Локальные признаки КР. Различать подпись на плане, таблицу и гипотезу по форме."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from shapely.geometry import Polygon

from cad_monolith.classify import classify_shape
from cad_monolith.params import Params

Rect = tuple[float, float, float, float]
THICKNESS = re.compile(r"(?:тщ\.|толщ(?:ина|\.)?)\s*плиты\s*(\d{2,4})(?:[.,]0+)?\s*мм", re.I)
LEVEL = re.compile(r"([+−-])(\d{1,3})[.,](\d{3})")
_HEAD_WORDS = ("тщ", "толщ", "толщина")  # с них начинается THICKNESS
FLOOR = re.compile(r"этаж\s+(\d{1,3})", re.I)


@dataclass(frozen=True)
class Line:
    text: str
    bounds: Rect

    def inside(self, box: Rect) -> bool:
        x, y, r, b = self.bounds
        return box[0] <= x < r <= box[2] and box[1] <= y < b <= box[3]

    def overlaps(self, box: Rect) -> bool:
        x, y, r, b = self.bounds
        return x < box[2] and r > box[0] and y < box[3] and b > box[1]

    @property
    def z_mm(self) -> int | None:
        match = LEVEL.fullmatch(self.text)
        if not match:
            return None
        sign, metres, mm = match.groups()
        return (1 if sign == "+" else -1) * (int(metres) * 1000 + int(mm))


@dataclass(frozen=True)
class Tag:
    thickness_mm: int
    label: Line
    top: Line | None


def _same_place(a: Line, b: Line) -> bool:
    step = 0.1 * (a.bounds[3] - a.bounds[1])
    return a.text == b.text and all(
        abs(p - q) <= step for p, q in zip(a.bounds, b.bounds, strict=True)
    )


def _word(text: str) -> str:
    return text.strip(".,").casefold()


def _joined_words(left: Sequence[str], right: Sequence[str], *, overlap: bool) -> list[str] | None:
    """Слова двух кусков строки. Перекрытые куски обязаны повторять общее слово."""
    for size in range(min(len(left), len(right)), 0, -1):
        if [*map(_word, left[-size:])] == [*map(_word, right[:size])]:
            common = [max(p, q, key=len) for p, q in zip(left[-size:], right[:size], strict=True)]
            return [*left[:-size], *common, *right[size:]]
    return None if overlap else [*left, *right]


def bold_lines(lines: Sequence[Line]) -> list[Line]:
    """Подписи толщины, разорванные жирным текстом.

    Жирный текст PDF печатает дважды со сдвигом меньше точки, и чтение строк рвёт обе копии на
    куски внахлёст: «тщ», «тщ. . плиты», «плиты 200», «200 мм», «мм». Куски сшиваются только по
    общему слову, поэтому прочитанное число стоит на листе само, а не складывается из частей.
    """
    found: list[Line] = []
    pieces = [s for s in lines if s.text and not THICKNESS.fullmatch(s.text)]
    for first in pieces:
        if _word(first.text.split()[0]) not in _HEAD_WORDS:
            continue
        x, y, end, b = first.bounds
        height = b - y
        words = [w for w in first.text.split() if _word(w)]
        row = sorted(
            (s for s in pieces
             if s is not first and abs(s.bounds[1] - y) <= 0.1 * height
             and abs(s.bounds[3] - b) <= 0.1 * height and s.bounds[0] >= x - 0.1 * height),
            key=lambda s: (s.bounds[0], s.bounds[2]),
        )
        for piece in row:
            if THICKNESS.fullmatch(" ".join(words)) or piece.bounds[0] > end + 0.5 * height:
                break
            more = _joined_words(words, [w for w in piece.text.split() if _word(w)],
                                 overlap=piece.bounds[0] < end - 0.1 * height)
            if more is None:
                break
            words, end = more, max(end, piece.bounds[2])
        line = Line(" ".join(words), (x, y, end, b))
        if THICKNESS.fullmatch(line.text) and not any(
            q.text == line.text and abs(q.bounds[0]-x) <= height and abs(q.bounds[1]-y) <= height
            for q in found
        ):
            found.append(line)
    return found


def slab_tags(lines: Sequence[Line], plan: Rect, excluded: Sequence[Rect]) -> list[Tag]:
    local = [s for s in [*lines, *bold_lines(lines)]
             if s.inside(plan) and not any(s.overlaps(b) for b in excluded)]
    levels: list[Line] = []
    for line in local:
        # Вторая копия жирной отметки — та же отметка.
        if line.z_mm is not None and not any(_same_place(line, s) for s in levels):
            levels.append(line)
    tags: list[Tag] = []
    for label in local:
        match = THICKNESS.fullmatch(label.text)
        if not match or int(match[1]) <= 0:
            continue
        x, y, r, b = label.bounds
        # Подписи парой над/под выноской. Две возможные отметки — отказ.
        candidates = [
            s for s in levels
            if x <= (s.bounds[0] + s.bounds[2]) / 2 <= r
            and 0.5 * (b - y) <= y - s.bounds[1] <= 2.2 * (b - y)
        ]
        tags.append(Tag(int(match[1]), label, candidates[0] if len(candidates) == 1 else None))
    return tags


def floors(title: str) -> list[int]:
    """Только явно названные положительные этажи, без номеров корпуса и отметок."""
    if "этаж" not in title.lower():
        return []
    nums = [int(n) for n in re.findall(r"\+(\d{1,3})(?![\d.,])", title)]
    if not nums or min(nums) < 1:
        return []
    if len(nums) == 2 and re.search(r"\bпо\s*\+", title, re.I):
        return list(range(nums[0], nums[1] + 1)) if nums[0] < nums[1] else []
    if len(nums) == 1 or (len(nums) == 2 and " и +" in title and nums[0] < nums[1]):
        return nums
    return []


def table_levels(lines: Sequence[Line], expected: Sequence[int]) -> dict[int, Line]:
    """Таблица вне ROI допускается только с явными заголовками и совпадением этажей."""
    headers = [s for s in lines if s.text.casefold() == "отм. верха плиты"]
    if len(headers) != 1 or len(expected) < 2:
        return {}
    x, y, r, b = headers[0].bounds
    h = b - y
    if h <= 0:
        return {}
    tops = [s for s in lines if s.z_mm is not None and x <= (s.bounds[0]+s.bounds[2])/2 <= r]
    found: dict[int, Line] = {}
    for line in lines:
        floor = FLOOR.fullmatch(line.text)
        left, row, right, _ = line.bounds
        if not floor or not (x - 3 * (r - x) <= left < right < x and y < row <= y + 20 * h):
            continue
        choices = [s for s in tops if abs(s.bounds[1] - row) < 0.4 * h]
        number = int(floor[1])
        if len(choices) != 1 or number in found:
            return {}
        found[number] = choices[0]
    if sorted(found) != list(expected):
        return {}
    values = [found[i].z_mm for i in expected]
    if any(a is None or z is None or a >= z for a, z in pairwise(values)):
        return {}
    return found


def section_pairs(
    lines: Sequence[Line], thickness: int, controls: set[int]
) -> list[tuple[Line, Line]]:
    """Повторяющиеся пары верх/низ с независимой отметкой на контрольном разрезе."""
    groups: dict[int, list[tuple[Line, Line]]] = {}
    for line in lines:
        z = line.z_mm
        if z is None or z not in controls or thickness <= 0:
            continue
        x, y, r, b = line.bounds
        below = [
            s for s in lines if s.z_mm == z - thickness
            and abs(s.bounds[0] - x) <= (r - x) / 2
            and b < s.bounds[1] < y + 6 * (b - y)
        ]
        if len(below) == 1:
            group = groups.setdefault(z, [])
            if all(abs(x - prev.bounds[0]) > r-x for prev, _ in group):
                group.append((line, below[0]))
    repeated = [v for v in groups.values() if len(v) >= 2]
    return repeated[0] if len(repeated) == 1 else []


@dataclass(frozen=True)
class ShapeEvidence:
    kind: str
    long_mm: int
    short_mm: int
    fill: float
    complex_shape: bool
    nearby_voids: int


def shape_evidence(
    pg: Polygon, openings: Sequence[Polygon], k: float, params: Params,
    slab_bounds: Rect | None = None,
) -> ShapeEvidence:
    if not math.isfinite(k) or k <= 0 or pg.is_empty or not pg.is_valid or pg.area <= 0:
        raise ValueError("invalid_shape_or_scale")
    kind, info = classify_shape(pg, k, params, with_thickness=False)
    complex_shape = bool(info.get("complex"))
    nearby = sum(pg.distance(o) * k <= 100 for o in openings)
    # Топологический признак группы стен у шахт, не самостоятельный объём.
    if complex_shape and slab_bounds is not None:
        x, y, r, b = slab_bounds
        left, top, right, bottom = pg.bounds
        if right-left >= 0.9*(r-x) and bottom-top >= 0.9*(b-y):
            kind = "perimeter_review"
        elif nearby >= 2:
            kind = "core_candidate"
    elif complex_shape and nearby >= 2:
        kind = "core_candidate"
    return ShapeEvidence(
        kind, info["rect_L_mm"], info["rect_T_mm"], info["rect_fill"], complex_shape, nearby
    )
