"""Сетка плана нескольких корпусов с общими осями: «1/2.1», «8-10.А», «10/9».

У сблокированных корпусов один план: ряд цифр складывается из рядов корпусов («10.1…10.3»,
«9.1…9.3»), ряд букв общий или продолжается от корпуса к корпусу («2.А…2.Г», «1/2.Д», «1.Е…1.К»).
Что это один план, а не соседние, доказывает составная марка: корпуса ряда цифр обязаны совпасть
с корпусами ряда букв. Линии осей здесь не проверяются, это дело `line_plans`.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Final

from cad_monolith.axes import Axes, Window, Word
from cad_monolith.axis_markers import Bubble, Marks, region_marks
from cad_monolith.prefix_grid import Letter, _column, _inside, _same, _series, _single

# «8.1», «8-10.А», «1/2.3»; граница корпусов «10/9» и край ряда «10» — без точки.
_MARK: Final = re.compile(r"(\d{1,3})(?:([/-])(\d{1,3}))?(?:\.([А-Я]|[1-9]\d?))?")
# Ряд марок одного направления не короче, чем у плана одного корпуса.
_MIN_ROW: Final = 4


@dataclass(frozen=True)
class Mark:
    buildings: frozenset[int]
    axis: str | None

    @property
    def letter(self) -> str | None:
        return self.axis if self.axis and self.axis.isalpha() else None

    @property
    def number(self) -> int | None:
        return int(self.axis) if self.axis and self.axis.isdigit() else None


def parse(label: str) -> Mark | None:
    match = _MARK.fullmatch(label)
    if not match:
        return None
    first, sign, last, axis = match.groups()
    a, b = int(first), int(last or first)
    if (sign and a == b) or (sign == "-" and a > b):
        return None
    return Mark(frozenset(range(a, b+1) if sign == "-" else (a, b)), axis)


def _joined(marks: dict[str, Mark]) -> frozenset[int]:
    """Корпуса с общим рядом букв, связанные составными марками; иначе пусто."""
    letters = [m for m in marks.values() if m.letter]
    if len({m.letter for m in letters}) != len(letters) or len(letters) < _MIN_ROW:
        return frozenset()
    links = [m.buildings for m in marks.values() if len(m.buildings) > 1]
    group = letters[0].buildings
    while grown := [q for q in links if q & group and not q <= group]:
        group = group.union(*grown)
    if len(group) < 2 or any(not m.buildings <= group for m in letters):
        return frozenset()
    return group


def dotted(ws: Sequence[Word]) -> list[Word]:
    """Подписи осей общего плана. Пусто, если корпуса на листе ничем не связаны.

    Число с точкой чужого корпуса — марка разреза: она рядом букв не подтверждена.
    """
    known = {w[4]: m for w in ws if (m := parse(w[4]))}
    group = _joined({name: m for name, m in known.items() if m.axis or len(m.buildings) > 1})
    if not group or sum(m.number is not None and m.buildings <= group
                        for m in known.values()) < _MIN_ROW:
        return []
    return [w for w in ws if w[4] in known and known[w[4]].buildings <= group]


def ringed(ws: Sequence[Word], rings: list[Bubble], clip: Window) -> Marks:
    """Подписи внутри своих окружностей; `region_marks` ждёт в подписи косую черту."""
    found = region_marks([(*w[:4], f"{w[4]}/") for w in ws], rings, clip)
    return {label[:-1]: group for label, group in found.items()}


def _digits(row: Sequence[Mark]) -> bool:
    """Ряд вдоль плана: корпуса не перемежаются, номера внутри каждого идут подряд.

    Граница корпусов («10/9») стоит между ними, край ряда («10») — у своего корпуса.
    """
    runs: list[tuple[frozenset[int], list[int]]] = []
    for mark in row:
        number = mark.number
        if number is None:
            runs.append((mark.buildings, []))
        elif runs and runs[-1][1] and runs[-1][0] == mark.buildings:
            runs[-1][1].append(number)
        else:
            runs.append((mark.buildings, [number]))
    numbered = [buildings for buildings, numbers in runs if numbers]
    steps = {b-a for _, numbers in runs for a, b in pairwise(numbers)}
    return (len(set(numbered)) == len(numbered) and steps in ({1}, {-1})
            and all((bool(a[1]) != bool(b[1]) and a[0] & b[0]) or (a[1] and b[1])
                    for a, b in pairwise(runs)))


def grids(marks: Marks) -> list[tuple[Axes, Marks, Window]]:
    """Возможные сетки общего плана. Выбор между ними делают линии осей."""
    known = {label: m for label in marks if (m := parse(label))}
    result: list[tuple[Axes, Marks, Window]] = []
    seen: set[tuple[object, ...]] = set()
    for rot in (0, 90):
        digits: list[tuple[str, float, float, float]] = []
        letters: list[Letter] = []
        names: dict[tuple[str, float, float], str] = {}
        for label, m in known.items():
            for b in marks[label]:
                x, y = (b.y, b.x) if rot == 90 else (b.x, b.y)
                if m.letter:
                    letters.append((m.letter, x, y, b.radius))
                    names[m.letter, x, y] = label
                else:
                    digits.append((label, x, y, b.radius))
        for _, _, edge, radius in digits:
            row = sorted((d for d in digits if abs(d[2]-edge) < radius and _same(d[3], radius)),
                         key=lambda d: d[1])
            labels = [d[0] for d in row]
            if (len(row) < _MIN_ROW or len(set(labels)) != len(row)
                    or not _digits([known[name] for name in labels])):
                continue
            buildings = frozenset().union(*(known[name].buildings for name in labels))
            xs = {i: d[1] for i, d in enumerate(row, 1)}
            for half in (-1, 1):
                for sign in (-1, 1):
                    column = _column(letters, xs.values(), edge, radius, sign, half)
                    if not _series(column):
                        continue
                    own = {ch: names[ch, x, y] for ch, x, y, _ in column}
                    if buildings != frozenset().union(*(known[s].buildings for s in own.values())):
                        continue
                    grid = Axes(xs, {ch: y for ch, _, y, _ in column}, [edge],
                                sorted({c[1] for c in column}), adaptive_fallback=True,
                                rotation_deg=rot,
                                building_suffix="/".join(map(str, sorted(buildings))),
                                x_labels=dict(enumerate(labels, 1)), y_labels=own)
                    key = (rot, tuple(xs.values()), tuple(sorted(grid.y_by_let.items())))
                    if key not in seen:
                        seen.add(key)
                        local, window = _inside(grid, marks)
                        result.append((grid, _single(local, grid), window))
    return result
