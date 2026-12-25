"""Сетка вида по маркам местных осей со своей линией. Только синтетика."""

import math
from itertools import pairwise

import pymupdf

from cad_monolith import mark_grid
from cad_monolith.axes import Word
from cad_monolith.mark_grid import MarkGrid, Refusal
from cad_monolith.params import load_params

type Path = dict[str, object]

R = 11.3
CLIP = (0.0, 0.0, 3000.0, 2000.0)
P = load_params(None)
TOP, LEFT = 100.0, 100.0
XS = {"1/Ж": 300.0, "1п": 480.0, "2п": 560.0, "3п": 700.0}
YS = {"Ап": 400.0, "Бп": 600.0, "Вп": 900.0}


def _line(a: tuple[float, float], b: tuple[float, float], width: float = 0.24) -> Path:
    rect = pymupdf.Rect(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
    return {"type": "s", "width": width, "rect": rect,
            "items": [("l", pymupdf.Point(a), pymupdf.Point(b))]}


def _ring(x: float, y: float, radius: float = R, *, seat: bool = True, gap: int = 0) -> list[Path]:
    """Кольцо из 24 хорд отдельными путями; `gap` убирает столько хорд подряд."""
    pts = [(x+radius*math.cos(j*math.pi/12), y+radius*math.sin(j*math.pi/12)) for j in range(24)]
    paths = [_line(a, b) for a, b in list(pairwise(pts + pts[:1]))[gap:]]
    if seat:
        rect = pymupdf.Rect(x-radius, y-radius, x+radius, y+radius)
        paths.append({"type": "f", "items": [("re", rect)], "rect": rect})
    return paths


def _word(x: float, y: float, label: str) -> Word:
    return (x-6, y-7, x+6, y+7, label)


def _mark(x: float, y: float, label: str, **kwargs: object) -> tuple[list[Path], Word]:
    radius = kwargs.get("radius", R)
    assert isinstance(radius, float)
    return _ring(x, y, radius), _word(x, y, label)


def _plan(
    xs: dict[str, float] | None = None, ys: dict[str, float] | None = None, *,
    length: float = 900.0,
) -> tuple[list[Path], list[Word]]:
    """Ряд марок сверху и колонка слева, от каждой марки — линия оси через весь план."""
    paths: list[Path] = []
    words: list[Word] = []
    for label, x in (XS if xs is None else xs).items():
        ring, word = _mark(x, TOP, label)
        paths += [*ring, _line((x, TOP+R), (x, TOP+R+length))]
        words.append(word)
    for label, y in (YS if ys is None else ys).items():
        ring, word = _mark(LEFT, y, label)
        paths += [*ring, _line((LEFT+R, y), (LEFT+R+length, y))]
        words.append(word)
    return paths, words


def _grid(paths: list[Path], words: list[Word], *, solo: bool = False) -> MarkGrid | Refusal:
    found = mark_grid.marks(words, mark_grid.rings(paths), CLIP)
    return mark_grid.locate(found, paths, CLIP, P, solo=solo)


def test_local_marks_with_foreign_neighbours_make_one_grid() -> None:
    grid = _grid(*_plan())
    assert isinstance(grid, MarkGrid)
    # Ось соседнего корпуса «1/Ж» стоит в том же ряду и остаётся осью вида.
    assert grid.x == XS and grid.y == YS and not grid.loose
    assert list(grid.x) == ["1/Ж", "1п", "2п", "3п"]


def test_label_forms() -> None:
    for label in ("1п", "32п", "Юп", "Жн", "32п/1", "8/4п", "Ин/6"):
        assert mark_grid.is_local(label), label
    for label in ("1", "А", "1/Ж", "8/А", "7/5", "А'"):
        assert not mark_grid.is_local(label), label


def test_plain_grid_is_left_to_the_regular_reader() -> None:
    refusal = _grid(*_plan({"1": 300.0, "2": 480.0, "3": 560.0},
                           {"А": 400.0, "Б": 600.0, "В": 900.0}))
    assert isinstance(refusal, Refusal) and refusal.reason == "no_local_marks"


def test_site_axis_in_double_ring_stays_outside() -> None:
    paths, words = _plan()
    for label, x in {"1": 310.0, "2": 500.0, "3": 650.0}.items():
        # Наружное кольцо разомкнуто у линии оси, как на листе.
        paths += [*_ring(x, 40.0), *_ring(x, 40.0, 14.2, seat=False, gap=2),
                  _line((x, 54.2), (x, 1000.0))]
        words.append(_word(x, 40.0, label))
    grid = _grid(paths, words)
    assert isinstance(grid, MarkGrid) and grid.x == XS


def test_shifted_mark_without_own_line_is_dropped_not_guessed() -> None:
    paths, words = _plan()
    # Марка вынесена вбок на выноске: линии через её центр нет.
    paths += _ring(620.0, TOP)
    words.append(_word(620.0, TOP, "10п"))
    paths.append(_line((640.0, 150.0), (640.0, 1000.0)))
    grid = _grid(paths, words)
    assert isinstance(grid, MarkGrid) and "10п" not in grid.x and grid.loose == ("10п",)
    # Место марки уходит в портал: пролёт через неё масштаб не доказывает.
    assert grid.loose_at == ((620.0, TOP),)
    record = mark_grid.replace_candidate({"roi": 1, "bounds_norm": [0, 0, 1, 1]}, grid)
    assert record["mark_grid"] == {
        "replaced": "unconfirmed_axes", "loose_marks": ["10п"], "loose_pt": [[620.0, TOP]]}


def test_replaced_grid_keeps_warnings_of_the_regular_reader() -> None:
    grid = _grid(*_plan())
    assert isinstance(grid, MarkGrid)
    prior = {"roi": 1, "bounds_norm": [0, 0, 1, 1], "marker_warnings": ["1/А: повтор"],
             "multi_building": True, "building_suffixes": ["А", "Б"]}
    record = mark_grid.replace_candidate(prior, grid)
    assert {key: record.get(key) for key in prior} == prior


def test_loose_mark_of_another_size_has_no_place_in_the_grid() -> None:
    paths, words = _plan()
    ring, word = _mark(620.0, TOP, "10п", radius=16.0)
    grid = _grid([*paths, *ring], [*words, word])
    assert isinstance(grid, MarkGrid) and grid.loose == ("10п",) and not grid.loose_at


def test_short_axis_needs_the_same_mark_at_both_ends() -> None:
    short = {"1п": 300.0, "2п": 480.0, "3п": 560.0}
    paths, words = _plan(short, length=200.0)
    lone = _grid(paths, words)
    # 200 pt меньше порога суммы штрихов: одной марки на оси мало.
    assert isinstance(lone, Refusal) and lone.reason == "no_local_marks"
    for label, x in short.items():
        paths += _ring(x, TOP+2*R+200.0)
        words.append(_word(x, TOP+2*R+200.0, label))
    for label, y in YS.items():
        paths += _ring(LEFT+2*R+200.0, y)
        words.append(_word(LEFT+2*R+200.0, y, label))
    both = _grid(paths, words)
    assert isinstance(both, MarkGrid) and both.x == short and both.y == YS


def test_pair_of_marks_without_a_line_between_proves_nothing() -> None:
    paths: list[Path] = []
    words: list[Word] = []
    for label, x in {"1п": 300.0, "2п": 480.0, "3п": 560.0}.items():
        for y in (TOP, 500.0):
            paths += _ring(x, y)
            words.append(_word(x, y, label))
        # Только короткий обрывок у верхней марки.
        paths.append(_line((x, TOP+R), (x, TOP+R+40.0)))
    refusal = mark_grid.locate(
        mark_grid.marks(words, mark_grid.rings(paths), CLIP), paths, CLIP, P)
    assert isinstance(refusal, Refusal) and refusal.reason == "no_local_marks"


def test_same_label_on_two_lines_is_a_refusal() -> None:
    paths, words = _plan()
    ring, word = _mark(820.0, TOP, "2п")
    paths += [*ring, _line((820.0, TOP+R), (820.0, 1000.0))]
    words.append(word)
    refusal = _grid(paths, words)
    assert isinstance(refusal, Refusal) and refusal.reason == "mark_repeated"
    assert refusal.details == ["2п"]


def test_two_marks_on_one_line_are_a_refusal() -> None:
    paths, words = _plan()
    ring, word = _mark(480.0, 1100.0, "9п")
    paths += ring
    words.append(word)
    refusal = _grid(paths, words)
    assert isinstance(refusal, Refusal) and refusal.reason == "marks_on_one_line"


def test_mark_at_a_crossing_is_a_refusal() -> None:
    paths, words = _plan()
    ring, word = _mark(480.0, 600.0, "7п")
    paths += ring
    words.append(word)
    refusal = _grid(paths, words)
    assert isinstance(refusal, Refusal) and refusal.reason == "mark_two_directions"


def test_small_marks_of_an_overview_scheme_are_not_mixed_in() -> None:
    paths, words = _plan()
    for label, x in {"1": 1500.0, "2": 1530.0}.items():
        paths += [*_ring(x, 300.0, 6.8), _line((x, 306.8), (x, 900.0))]
        words.append((x-3, 296.0, x+3, 304.0, label))
    grid = _grid(paths, words)
    assert isinstance(grid, MarkGrid) and grid.x == XS


def test_too_few_axes_in_one_direction() -> None:
    refusal = _grid(*_plan(ys={"Ап": 400.0, "Бп": 600.0}))
    assert isinstance(refusal, Refusal) and refusal.reason == "few_marks"


def test_open_ring_or_two_words_is_not_a_mark() -> None:
    paths, words = _plan()
    extra = [*_ring(900.0, TOP, gap=3), _line((900.0, TOP+R), (900.0, 1000.0))]
    assert "4п" not in mark_grid.marks(
        [*words, _word(900.0, TOP, "4п")], mark_grid.rings(paths+extra), CLIP)
    closed = [*_ring(900.0, TOP), _line((900.0, TOP+R), (900.0, 1000.0))]
    two = [*words, (892.0, 93.0, 899.0, 107.0, "4"), (901.0, 93.0, 908.0, 107.0, "п")]
    assert not {"4", "п", "4п"} & mark_grid.marks(two, mark_grid.rings(paths+closed), CLIP).keys()
    # Кольцо, вылезшее за рамку вида, маркой вида не считается.
    inside = mark_grid.marks(words, mark_grid.rings(paths), (305.0, 0.0, 3000.0, 2000.0))
    assert "1/Ж" not in inside and "1п" in inside


def test_candidate_is_replaced_only_when_regular_grid_is_unconfirmed() -> None:
    regular = {"roi": 1, "bounds_norm": [0, 0, 1, 1], "building_axes": {},
               "axes": {"x_pt": {"1": 1.0}, "y_pt": {"А": 2.0}, "rotation_deg": 0}}
    assert not mark_grid.confirmed(regular)
    assert not mark_grid.confirmed({**regular, "line_confirmed_marks": ["1"]})
    assert mark_grid.confirmed({**regular, "line_confirmed_marks": ["1", "А"]})
    assert not mark_grid.confirmed({"roi": 1, "bounds_norm": [0, 0, 1, 1], "axes": None,
                                    "building_axes": {}, "reason": "нет ряда"})
    grid = _grid(*_plan())
    assert isinstance(grid, MarkGrid)
    got = mark_grid.replace_candidate({**regular, "reason": "нет ряда"}, grid)
    assert got["building_axes"] == {} and got["line_confirmed_marks"] == sorted(grid.labels)
    assert got["axes"] == {"x_pt": XS, "y_pt": YS, "rotation_deg": 0}
    assert got["mark_grid"] == {"replaced": "нет ряда", "loose_marks": []}
    assert mark_grid.confirmed(got)


def test_short_axis_starting_at_a_lone_mark_is_enough_when_long() -> None:
    short = {"1п": 300.0, "2п": 480.0, "3п": 560.0}
    paths, words = _plan(short, length=260.0)
    assert isinstance(_grid(paths, words), Refusal)
    grid = _grid(paths, words, solo=True)
    assert isinstance(grid, MarkGrid) and grid.x == short and grid.y == YS


def test_line_that_does_not_reach_the_lone_mark_proves_nothing() -> None:
    paths: list[Path] = []
    words: list[Word] = []
    for label, x in {"1п": 300.0, "2п": 480.0, "3п": 560.0}.items():
        paths += [*_ring(x, TOP), _line((x, TOP+4*R), (x, TOP+4*R+300.0))]
        words.append(_word(x, TOP, label))
    refusal = _grid(paths, words, solo=True)
    assert isinstance(refusal, Refusal) and refusal.reason == "no_local_marks"


def _caption(x: float, y: float, label: str, half: float, height: float = 14.0) -> Word:
    return (x-half, y-height/2, x+half, y+height/2, label)


# Подпись с цифрой «1» ещё помещается в 2,4 радиуса, с «2» и «3» — уже нет: СТ 29 и 30.
SERIES = {"32п/1": (300.0, 1.16*R), "32п/2": (480.0, 1.24*R), "32п/3": (560.0, 1.24*R)}


def _series(height: float) -> tuple[list[Path], list[Word]]:
    paths, words = _plan({})
    for label, (x, half) in SERIES.items():
        paths += [*_ring(x, TOP), _line((x, TOP+R), (x, 1000.0))]
        wide = half > 1.2*R
        words.append(_caption(x, TOP, label, half, height if wide else 14.0))
    return paths, words


def _long(paths: list[Path], words: list[Word]) -> MarkGrid | Refusal:
    found = mark_grid.marks(words, mark_grid.rings(paths), CLIP, long_captions=True)
    return mark_grid.locate(found, paths, CLIP, P)


def test_caption_wider_than_its_ring_is_a_mark_of_the_same_series() -> None:
    paths, words = _series(14.0)
    refusal = _grid(paths, words)
    assert isinstance(refusal, Refusal) and refusal.details == ["x=1", "y=3"]
    grid = _long(paths, words)
    assert isinstance(grid, MarkGrid)
    assert grid.x == {label: x for label, (x, _) in SERIES.items()} and not grid.loose
    # Строгое чтение — первым: длинные подписи не дополняют сетку, которой осей хватает.
    strict, extended = mark_grid.readings(words, mark_grid.rings(paths), CLIP)
    assert extended.keys()-strict.keys() == {"32п/2", "32п/3"} and not strict.keys()-extended.keys()


def test_word_of_another_type_size_over_a_ring_is_not_a_mark() -> None:
    paths, words = _series(21.0)
    refusal = _long(paths, words)
    assert isinstance(refusal, Refusal) and refusal.reason == "few_marks"
    assert refusal.details == ["x=1", "y=3"]
    assert len(list(mark_grid.readings(words, mark_grid.rings(paths), CLIP))) == 1


def test_wide_caption_alone_proves_nothing() -> None:
    word = _caption(300.0, TOP, "32п/2", 1.24*R)
    assert not mark_grid.marks([word], mark_grid.rings(_ring(300.0, TOP)), CLIP, long_captions=True)
    # Марка другого размера о подписи этого кольца тоже ничего не говорит.
    small = _caption(600.0, TOP, "1п", 6.0)
    rings = mark_grid.rings([*_ring(300.0, TOP), *_ring(600.0, TOP, 8.0)])
    assert list(mark_grid.marks([word, small], rings, CLIP, long_captions=True)) == ["1п"]
