"""Искусственная плита 10 х 6 м, балка длиной 8 м."""

from copy import deepcopy
from dataclasses import replace

import pytest
from run import PARAMS, add_floor, geometry, run
from sections import Cut, dimensions, index


def rect(x, y, u, v):
    return [[[(x, y), (u, y), (u, v), (x, v), (x, y)]]]


def base(z=3000):
    return {
        "view": "1",
        "page": 1,
        "rotation": 0,
        "top": z,
        "thickness": 200,
        "slab": rect(0, 0, 10, 6),
        "slab_pt": rect(0, 0, 1000, 600),
        "volume_m3": 12,
        "mm_per_pt": 10,
        "zones_pt": [],
        "supports_pt": [],
        "transform": [0.01, 0, 0, 0.01, 0, 0],
        "items": [
            {
                "id": "b1",
                "details": {
                    "label": "300х600(h)",
                    "section_source": "own_label",
                    "b_mm": 300,
                    "h_mm": 600,
                    "slab_t_mm": [200],
                    "label_pt": [100, 100, 150, 110],
                },
                "polygons_pt": rect(100, 110, 900, 140),
            }
        ],
    }


CUT = Cut(
    "1",
    (300, 300, 600),
    frozenset({3000, 2800, 2400}),
    (),
    False,
    frozenset(),
    None,
    None,
)


def test_net_slab_and_beam():
    row = add_floor(base(), [CUT], [])
    (b,) = row["beams"]
    assert (b["bottom_mm"], b["top_mm"]) == (2400, 3000)
    assert b["volume_m3"] == pytest.approx(1.44)
    assert row["deduction"] == pytest.approx(0.48)
    slab = geometry(row["slab"])
    assert slab.area == pytest.approx(60 - 2.4)
    assert slab.intersection(geometry(b["polygons_m"])).area == 0


def test_supports_and_duplicated_views():
    f = base()
    data = {
        "schema": "cad_beams.input.v1",
        "frames": [
            {
                "floors": [f, deepcopy(f)],
                "verticals": [
                    {"lo": 1000, "hi": 2800, "polygons": rect(4, 1, 5, 2)},
                    {"lo": 3000, "hi": 3200, "polygons": rect(1, 1, 2, 2)},
                ],
            }
        ],
    }
    (row,) = run(data, {1: [CUT]})["floors"]
    (b,) = row["beams"]
    assert b["volume_m3"] == pytest.approx(7 * 0.3 * 0.6)
    assert len(b["polygons_m"]) == 2
    assert row["deduction"] == pytest.approx(7 * 0.3 * 0.2)


def test_raised_and_rotated():
    f = base()
    f.update(
        transform=[0, 0.01, -0.01, 0, 10, 20], slab=rect(10, 10, 16, 20), rotation=90
    )
    row = add_floor(f, [replace(CUT, levels=frozenset({3300, 3000, 2800, 2700}))], [])
    (b,) = row["beams"]
    assert b["bottom_mm"] == 2700 and b["top_mm"] == 3300
    assert geometry(b["polygons_m"]).bounds == pytest.approx((11.1, 11, 11.4, 19))
    assert row["deduction"] == pytest.approx(0.48)


def test_repeated_levels_and_relative_cuts():
    obstacles = []
    for z in [0, 3500]:
        row = add_floor(
            base(z), [replace(CUT, levels=frozenset(), relative=True)], obstacles
        )
        assert row["top"] == row["beams"][0]["top_mm"] == z


@pytest.mark.parametrize(
    "bad", ["repeat", "conflict", "label", "zone", "unknown", "level"]
)
def test_hold(bad):
    f = base()
    b = f["items"][0]
    cuts = [CUT]
    if bad == "repeat":
        b["repeated"] = True
    if bad == "conflict":
        cuts.append(replace(CUT, name="3"))
    if bad == "label":
        b["details"]["label"] = "300x900(h)"
    if bad == "zone":
        f["zones_pt"] = [rect(500, 100, 520, 160)]
    if bad == "unknown":
        cuts = []
    if bad == "level":
        f["top"] = 4000
    assert add_floor(f, cuts, []) is None


def test_span_requires_own_label_and_both_ends():
    f = base()
    extra = deepcopy(f["items"][0])
    extra["id"] = "b2"
    extra["polygons_pt"] = rect(100, 220, 900, 250)
    extra["details"].update(
        section_source=None,
        h_mm=None,
        reason="no_own_label",
        seen_share=0.9,
        h_candidate_mm=600,
        ends=["support", "beam"],
    )
    f["items"].append(extra)
    assert len(add_floor(deepcopy(f), [CUT], [])["beams"]) == 2
    extra["details"]["ends"] = ["support", "unknown"]
    assert len(add_floor(f, [CUT], [])["beams"]) == 1


def test_label_and_cross_sheet_ambiguity():
    assert dimensions("200...400х600(h)") == (200, 400, 600)
    assert dimensions("400…200×600") is None
    local = [
        (10, 10, "5(1)"),
        (100, 100, "5-5"),
        (125, 130, "отм. верха плиты"),
        (120, 150, "300х600(h)"),
    ]
    remote = [(100, 20, "по5(1)")]
    assert index({2: local, 9: remote}, PARAMS)[9][0].position(4000, 200, 600) == 4000
    assert index({2: local, 3: local, 9: remote}, PARAMS)[9] == []
