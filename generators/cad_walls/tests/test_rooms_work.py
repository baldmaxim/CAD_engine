"""cad_walls v1.38: предел работы блока `rooms` на плотном фоне (синтетика)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from cad_walls.params import DEFAULT_PARAMS_PATH, Params, load_params
from cad_walls.room_open import runs
from cad_walls.room_work import CHUNK, Indices, TooMuchError, Work
from tests import test_rooms
from tests.test_rooms import (
    Obj,
    Pt,
    Stroke,
    cut,
    items,
    num,
    rooms,
    shell,
    stroke,
    text,
    unplaced,
    wall,
)
from tests.test_rooms_open import (
    ENTRY,
    KITCHEN_DOOR,
    KNOWN,
    LOST,
    OUTLINE,
    dashes,
    hatch,
    note,
    sides,
    zones,
)

Tune = Callable[..., Params]
SKIPPED = "линий на чертеже больше, чем блок обрабатывает: пропущено шагов {}, часть помещений"


@pytest.fixture
def tune(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tune:
    """Подменяет значения параметров у следующих вызовов `rooms`."""

    def apply(**values: float) -> Params:
        raw = json.loads(DEFAULT_PARAMS_PATH.read_text(encoding="utf-8"))
        for name, value in values.items():
            raw[name]["value"] = value
        path = tmp_path / "params.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        params = load_params(path)
        monkeypatch.setattr(test_rooms, "P", params)
        return params

    return apply


# --- пунктир рядом с подписью ---------------------------------------------------------------------


@pytest.mark.parametrize(("x", "found"), [(4000, 1), (5500, 1), (6200, 0), (9000, 0)])
@pytest.mark.parametrize("shade", [0.75, 0.0], ids=["grey", "black"])
def test_dashes_far_from_label_are_not_its_zone(x: float, found: int, shade: float) -> None:
    """Подпись в 1000 мм от стены: пунктир дальше 5000 мм от неё — чужая граница."""
    out = rooms(
        cut(shell(14000, 3000)),
        text({"1-1/1": (12000, 1500)}, zones=[note(1000, 1500, x * 3000 / 1e6)]),
        ink=dashes((x, 0), (x, 3000), shade=shade),
    )
    assert [sides(z) for z in zones(out)] == [[3000]] * found
    assert ("подписей зон без контура: 1" in str(out["message"])) == (not found)


# --- отменённые шаги ------------------------------------------------------------------------------


def two_plans() -> Obj:
    """Слева кухня с нишей, разделённые линией; справа отдельная замкнутая комната."""
    walls = [*cut(shell(5000, 3000)), wall("far", shell(2000, 1500, x=8000))]
    marks: dict[str, Pt] = {"1-1/1": (1000, 1500), "1-1/2": (4000, 700), "1-1/3": (9000, 800)}
    return rooms(walls, text(marks), ink=[stroke((3000, 0), (3000, 3000))])


@pytest.mark.parametrize("name", ["room_work_step_max", "room_work_max"])
def test_step_over_limit_is_dropped_whole(tune: Tune, name: str) -> None:
    """Деление грани не уложилось в предел: её марки без контура, соседняя комната на месте."""
    assert [r["mark"] for r in items(two_plans())] == ["1-1/1", "1-1/3", "1-1/2"]
    tune(**{name: 1})
    out = two_plans()
    (far,) = items(out)
    assert (far["mark"], far["reasons"]) == ("1-1/3", ["area_unverified", "no_opening"])
    assert unplaced(out) == {"1-1/1": "two_marks", "1-1/2": "two_marks"}
    assert (out["status"], out["marks_total"]) == ("partial", 3)
    assert SKIPPED.format(1) in str(out["message"])
    # предел — в операциях, а не в секундах: повтор даёт то же до байта
    assert json.dumps(two_plans()) == json.dumps(out)


def test_step_limit_does_not_add_up(tune: Tune) -> None:
    """Предел шага — у каждой зоны свой: дешёвые зоны не съедают работу друг друга."""
    walls = [wall(f"r{n}", shell(5000, 3000, x=6000.0 * n)) for n in range(4)]
    marks: dict[str, Pt] = {f"1-1/{n}": (6000.0 * n + 900, 1500) for n in range(4)}
    notes = [note(6000 * n + 4000, 1500, 6.0) for n in range(4)]
    ink = [s for n in range(4) for s in dashes((6000 * n + 3000, 0), (6000 * n + 3000, 3000))]

    def count() -> tuple[int, object, bool]:
        out = rooms(walls, text(marks, zones=notes), ink=ink)
        return len(zones(out)), out["steps_skipped"], SKIPPED.format(2) in str(out["message"])

    assert count() == (4, 0, False)
    # зона стоит 118 сравнений
    tune(room_work_step_max=150)
    assert count() == (4, 0, False)
    # предел листа — общий: двух последних зон нет, и это сказано
    tune(room_work_step_max=150, room_work_max=300)
    assert count() == (2, 2, True)


def test_niche_is_not_searched_among_thousands_of_lines(tune: Tune) -> None:
    """Грань наружу держит весь фон листа: ниша по пунктиру в ней не ищется и это сказано."""
    walls = cut(shell(5000, 3000), box(-100, 200, 0, 2800))
    marks: dict[str, Pt] = {"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}
    tiles: list[Stroke] = [stroke((x, -900), (x, -500), 0.6) for x in range(-2000, 6000, 100)]

    def run() -> Obj:
        words = text(marks, ("1-1/2", "Кухня-ниша", 6.0))
        return rooms(walls, words, ink=[*tiles, *dashes((3000, 0), (3000, 3000))])

    out = run()
    assert [r["mark"] for r in items(out)] == ["1-1/2"]
    assert ("пропущено шагов" in str(out["message"]), out["steps_skipped"]) == (False, 0)
    tune(room_niche_lines_max=50)
    out = run()
    assert out["steps_skipped"] == 1
    assert (items(out), unplaced(out)) == ([], {"1-1/1": "not_closed", "1-1/2": "not_closed"})
    assert SKIPPED.format(1) in str(out["message"])


def test_niche_in_closed_room_has_no_line_limit(tune: Tune) -> None:
    """Предел линий — только для грани наружу: фон внутри самой комнаты ниши не лишает."""
    tune(room_niche_lines_max=1)
    marks: dict[str, Pt] = {"1-1/1": (1000, 1500), "1-1/2": (4000, 700)}
    words = text(marks, ("1-1/2", "Кухня-ниша", 6.0))
    out = rooms(cut(shell(5000, 3000)), words, ink=dashes((3000, 0), (3000, 3000)))
    assert [r["mark"] for r in items(out)] == ["1-1/2"]


def test_dropped_step_makes_block_partial(tune: Tune) -> None:
    """Отменён поиск потерянной перегородки: комната построена без неё, и блок это не скрывает."""
    walls = cut(shell(5000, 3000), ENTRY)
    words = text({"1-1/1": (1000, 1500)}, ("1-1/1", "Комната", 15.0))
    # в проёме двери штриховки кладки нет
    known = [s for s in KNOWN if s[0] > 0 or not 900 < s[1] < 1900]
    ink = [*known, *OUTLINE, *hatch(LOST)]
    out = rooms(walls, words, [KITCHEN_DOOR], ink=ink)
    (room,) = items(out)
    assert (num(room, "area_mm2"), room["reasons"]) == (2950 * 3000, ["area_mismatch"])
    assert out["steps_skipped"] == 0
    tune(room_work_step_max=1)
    out = rooms(walls, words, [KITCHEN_DOOR], ink=ink)
    (room,) = items(out)
    # само помещение замечаний не получает: неполон только лист
    assert (num(room, "area_mm2"), room["reasons"]) == (5000 * 3000, [])
    assert (out["status"], out["steps_skipped"]) == ("partial", 1)
    assert SKIPPED.format(1) in str(out["message"])


# --- счётчик --------------------------------------------------------------------------------------


def test_pairs_are_the_same_in_chunks(tune: Tune) -> None:
    """Порции не теряют и не повторяют пар на своих границах."""
    count = 2 * CHUNK + 40
    at = np.random.default_rng(1).uniform(0, 3000, (count, 2))
    ends = np.stack([at, at + np.array((0, 90))], axis=1)
    lines = np.asarray(shapely.linestrings(ends), dtype=object)
    work = Work(tune())
    none: list[tuple[Indices, Indices]] = []
    parts = work.attempt(lambda: list(work.pairs(lines, 60.0)), none)
    got = [(int(a), int(b)) for i, j in parts for a, b in zip(i, j, strict=True)]
    i, j = np.triu_indices(count, k=1)
    near = shapely.distance(lines[i], lines[j]) <= 60.0
    assert sorted(got) == list(zip(i[near].tolist(), j[near].tolist(), strict=True))
    assert len(got) > CHUNK


def test_dense_background_stops_by_count(tune: Tune) -> None:
    """Плитка, где каждая линия рядом с каждой: работа прекращается по числу сравнений."""
    seg = np.array([[0.0, y, 400.0, y] for y in np.linspace(0, 1, 1500)])
    work = Work(tune(room_work_step_max=1_000_000))
    assert work.attempt(lambda: runs(seg, 300.0, work), None) is None
    assert work.skipped == 1
    # предел шага у следующего шага свой
    assert work.attempt(lambda: work.spend(900_000), None) is None
    assert work.skipped == 1
    with pytest.raises(TooMuchError):
        work.spend(200_000)
