"""Предел работы блока `rooms` (v1.38): плотный фон (плитка, штриховка) не съедает время листа.

Считаются сравнения линий, а не секунды: одинаковый вход даёт одинаковый вывод на любой машине.
Шаг, не уложившийся в предел, отменяется целиком: его помещения остаются без контура, остальные
шаги идут дальше.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import numpy.typing as npt
import shapely
from shapely import STRtree
from shapely.geometry import Polygon

from cad_walls.params import Params

Indices = npt.NDArray[np.int64]
# Линий в одной порции поиска соседей: пары всего листа в памяти не держатся.
CHUNK = 256
# Операция с фигурой в цикле стоит как столько сравнений чисел массивом.
LOOP = 20
# Пересечение линий при разрезании плоскости — вершина и новая ячейка.
CROSSING = 200


class TooMuchError(Exception):
    """Линий больше, чем блок обрабатывает за один шаг."""


class Work:
    """Счётчик сравнений: предел шага `room_work_step_max` и блока `room_work_max`."""

    def __init__(self, params: Params) -> None:
        self._step_max = params.count("room_work_step_max")
        self._total_left = params.count("room_work_max")
        self._step_left = 0
        self._lines_max = params.count("room_niche_lines_max")
        # отменённые шаги
        self.skipped = 0

    def few(self, face: Polygon, lines: npt.NDArray[np.object_]) -> bool:
        """Линий в грани не больше `room_niche_lines_max`; больше — шаг пропущен."""
        shapely.prepare(face)
        if np.count_nonzero(shapely.intersects(face, lines)) <= self._lines_max:
            return True
        self.skipped += 1
        return False

    def spend(self, count: int) -> None:
        self._step_left -= count
        self._total_left -= count
        if min(self._step_left, self._total_left) < 0:
            raise TooMuchError

    def attempt[T](self, step: Callable[[], T], otherwise: T) -> T:
        """Один шаг блока; работы больше предела — `otherwise`."""
        self._step_left = self._step_max
        try:
            return step()
        except TooMuchError:
            self.skipped += 1
            return otherwise

    def pairs(
        self, lines: npt.NDArray[np.object_], gap: float
    ) -> Iterator[tuple[Indices, Indices]]:
        """Пары линий не дальше `gap` порциями, каждая пара один раз."""
        tree = STRtree(lines)
        for start in range(0, len(lines), CHUNK):
            i, j = tree.query(lines[start : start + CHUNK], predicate="dwithin", distance=gap)
            self.spend(len(i))
            once = i + start < j
            yield i[once] + start, j[once]

    def crossings(self, lines: npt.NDArray[np.object_]) -> None:
        """Работа на разрезание плоскости этими линиями."""
        for i, _ in self.pairs(lines, 0.0):
            self.spend(CROSSING * len(i))
