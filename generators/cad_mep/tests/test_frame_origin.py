"""v16.13: начало DXF, записанное движком, проверяется раньше голосования."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cad_mep import frame as frame_mod
from cad_mep import plan as plan_mod
from cad_mep.errors import MepError
from cad_mep.params import load_params
from cad_mep.zones import ZoneArgs, extract_zones
from tests import synth
from tests.test_frame_peaks import DECOY_OX, SCALE, TRUE_OX, TRUE_OY, _dxf_points, _to_pt


def _crowded() -> tuple[np.ndarray, np.ndarray]:
    """Ложных пиков с полным числом голосов больше, чем проверяется: верный в них не входит."""
    dxf = _dxf_points()
    samples = frame_mod._pick(dxf, load_params(None).count("tie_vote_samples"))
    decoys = [
        _to_pt(samples, DECOY_OX - 1000.0 * i, TRUE_OY) for i in range(frame_mod.TIE_PEAKS + 2)
    ]
    return np.concatenate([_to_pt(dxf, TRUE_OX, TRUE_OY), *decoys]), dxf


def test_known_origin_saves_sheet_lost_by_voting() -> None:
    params = load_params(None)
    verts, dxf = _crowded()
    with pytest.raises(MepError) as lost:
        frame_mod.find_frame(verts, dxf, SCALE, params)
    assert lost.value.code == "frame_mismatch"

    frame, stats = frame_mod.find_frame(verts, dxf, SCALE, params, (TRUE_OX, TRUE_OY))
    assert abs(frame.ox - TRUE_OX) < 0.01 and abs(frame.oy - TRUE_OY) < 0.01
    assert stats.share_under_limit >= params.num("tie_min_share")


def test_wrong_origin_is_rejected_and_voting_works() -> None:
    params = load_params(None)
    dxf = _dxf_points()
    verts = _to_pt(dxf, TRUE_OX, TRUE_OY)
    assert frame_mod.find_frame(verts, dxf, SCALE, params, (TRUE_OX + 40, TRUE_OY)) == (
        frame_mod.find_frame(verts, dxf, SCALE, params)
    )


def test_wrong_origin_does_not_hide_mismatch() -> None:
    verts, dxf = _crowded()
    with pytest.raises(MepError) as lost:
        frame_mod.find_frame(verts, dxf, SCALE, load_params(None), (TRUE_OX + 40, TRUE_OY))
    assert lost.value.code == "frame_mismatch"


@pytest.mark.parametrize(
    "body",
    [
        "",
        "[]",
        "{}",
        '{"origin_pdf_display_pt": [1]}',
        '{"origin_pdf_display_pt": [1, "2"]}',
        '{"origin_pdf_display_pt": [1, NaN]}',
        '{"origin_pdf_display_pt": [true, 2]}',
    ],
)
def test_unusable_checks_file_means_no_origin(tmp_path: Path, body: str) -> None:
    path = tmp_path / "cad_checks.json"
    path.write_text(body, encoding="utf-8")
    assert plan_mod.read_origin(path) is None
    assert plan_mod.read_origin(tmp_path / "missing.json") is None
    assert plan_mod.read_origin(None) is None


def test_zones_same_with_and_without_origin(tmp_path: Path) -> None:
    floor, _ = synth.build_zones_floor()
    files = synth.write_inputs(floor, tmp_path)
    checks = tmp_path / "cad_checks.json"
    checks.write_text(
        json.dumps({"origin_pdf_display_pt": [synth.OX_PT, synth.OY_PT]}), encoding="utf-8"
    )
    assert plan_mod.read_origin(checks) == (synth.OX_PT, synth.OY_PT)
    base = (files["pdf"], 0, files["dxf"], files["scale"], files["preview"], None, tmp_path)
    plain = extract_zones(ZoneArgs(*base))["zones"]
    known = extract_zones(ZoneArgs(*base, checks))["zones"]
    assert isinstance(plain, list) and isinstance(known, list) and plain
    assert [z["room_mark"] for z in plain] == [z["room_mark"] for z in known]
    for a, b in zip(plain, known, strict=True):
        assert np.allclose(a["points"], b["points"], atol=1e-5)
