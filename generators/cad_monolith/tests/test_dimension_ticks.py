import pymupdf
import pytest

from cad_monolith.dimension_ticks import Control, consensus, controls


@pytest.mark.parametrize("broken", ["none", "baseline", "half", "label", "clip"])
def test_requires_complete_local_dimension(broken: str) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        if broken != "baseline":
            page.draw_line((50, 100), (250, 100), width=.25)
        for x in (50, 250):
            page.draw_line((x, 100), (x+2, 102), width=.25)
            if broken != "half":
                page.draw_line((x, 100), (x-2, 98), width=.25)
        start = 150-pymupdf.get_text_length("7000", fontsize=8)/2
        page.insert_text((start + (12 if broken == "label" else 0), 97), "7000", fontsize=8)
        got = controls(page, (0, 0, 251 if broken == "clip" else 400, 400))
        assert got == ([Control(False, 100, 50, 250, 7000)] if broken == "none" else [])


@pytest.mark.parametrize("line_width", [.24, .84])
def test_bold_marks_still_require_thin_dimension_line(line_width: float) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.draw_line((50, 100), (250, 100), width=line_width)
        for x in (50, 250):
            for d in (-2.4, 2.4):
                page.draw_line((x, 100), (x+d, 100-d), width=.84)
        page.insert_text((150-pymupdf.get_text_length("7000", fontsize=8)/2, 97),
                         "7000", fontsize=8)
        clip = (0, 0, 400, 400)
        assert not controls(page, clip)
        assert controls(page, clip, bold_ticks=True) == (
            [Control(False, 100, 50, 250, 7000)] if line_width < .6 else []
        )


def test_independent_dimensions_and_conflicts() -> None:
    items = [Control(direction, 20, x, x+100, 3500)
             for direction in (False, True) for x in (10,110)]
    assert consensus(items, .005) == (35., items)
    assert consensus(items[:2]*3, .005) is None
    assert consensus([*items[:3], Control(True, 40, 10, 110, 3500)], .005) is None
    assert consensus(items[:2]+[Control(True, 20, x, x+100, 7000) for x in (10,110)], .005) is None


@pytest.mark.parametrize("shift", [.02, .2])
def test_tick_halves_and_line_may_differ_only_by_rounding(shift: float) -> None:
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.draw_line((50, 100), (250, 100), width=.25)
        for x in (50, 250):
            page.draw_line((x, 100), (x+2, 102), width=.25)
            page.draw_line((x-shift, 100+shift/2), (x-shift-2, 98+shift/2), width=.25)
        page.insert_text((150-pymupdf.get_text_length("7000", fontsize=8)/2, 97),
                         "7000", fontsize=8)
        got = controls(page, (0, 0, 400, 400))
        assert [c.value for c in got] == ([7000] if shift < .1 else [])
        assert all(c.ratio == pytest.approx(35, abs=.01) for c in got)


@pytest.mark.parametrize(("pen", "skew", "found"), [(1.2, .24, True), (1.2, .4, False),
                                                    (1.5, 0., False)])
def test_wide_marks_are_read_only_on_request(pen: float, skew: float, found: bool) -> None:
    # Засечка пером 0,4 мм, концы округлены до шага печати 0,24 pt.
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=400, height=400)
        page.draw_line((50, 100), (250, 100), width=.24)
        for x in (50, 250):
            for d in (-2.4, 2.4):
                page.draw_line((x, 100), (x+d, 100-d+(skew if d > 0 else -skew)), width=pen)
        page.insert_text((150-pymupdf.get_text_length("7000", fontsize=8)/2, 97),
                         "7000", fontsize=8)
        clip = (0, 0, 400, 400)
        assert not controls(page, clip, bold_ticks=True)
        assert [c.value for c in controls(page, clip, bold_ticks=True, wide_ticks=True)] == (
            [7000] if found else [])
