"""Тесты генератора трасс на синтетическом этаже (tests/synth.py)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from ezdxf.entities.polyline import Polyline
from ezdxf.filemanagement import readfile
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union

from cad_mep import GENERATOR_VERSION
from cad_mep.layers import SAN_LAYERS
from cad_mep.params import canonical_sha256, load_params
from tests import synth

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "run_mep.py"
FOLDER = "p001_v01"
ELEVATION, HEIGHT = 47600, 3300
# по умолчанию: плита 200, пол 100, потолок 2700; ярусы 75 (вода) и 200 (пожарка) мм ниже плиты
SLAB_BOTTOM, CEILING = 3000, 2700
TIER1, TIER2 = 2925, 2800  # ярус 1 — вода, ярус 2 — АУП и ВПВ
ROUTE_LAYERS = [
    "M-OV-T1",
    "M-OV-T2",
    "M-PT-VPV",
    "M-PT-AUP",
    "M-VK-V1",
    "M-VK-T3",
    "M-VK-T4",
    "M-VK-K1",
]

Runner = Callable[..., subprocess.CompletedProcess[str]]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(
    inputs: dict[str, Path],
    out: Path,
    *,
    page_index: int = 0,
    elevation: int | None = None,
    height: int | None = None,
    scale: Path | None = None,
    params: Path | None = None,
    risers: Path | None = None,
    slab: int | None = None,
    clear: int | None = None,
    # подвесной потолок по проекту; None - допущение params с замечанием ceiling_height_assumed
    ceiling: int | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        "-I",
        str(RUN),
        "--pdf",
        str(inputs["pdf"]),
        "--page-index",
        str(page_index),
        "--view-dxf",
        str(inputs["dxf"]),
        "--scale",
        str(scale or inputs["scale"]),
        "--preview",
        str(inputs["preview"]),
        "--out",
        str(out),
        "--view-folder",
        FOLDER,
    ]
    if elevation is not None:
        cmd += ["--floor-elevation-mm", str(elevation)]
    if height is not None:
        cmd += ["--floor-height-mm", str(height)]
    if slab is not None:
        cmd += ["--slab-thickness-mm", str(slab)]
    if clear is not None:
        cmd += ["--clear-height-mm", str(clear)]
    if ceiling is not None:
        cmd += ["--ceiling-height-mm", str(ceiling)]
    if params is not None:
        cmd += ["--params", str(params)]
    if risers is not None:
        cmd += ["--risers", str(risers)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)


@pytest.fixture(scope="module")
def floor() -> synth.Floor:
    return synth.build_floor()


@pytest.fixture(scope="module")
def inputs(floor: synth.Floor, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return synth.write_inputs(floor, tmp_path_factory.mktemp("in"))


@pytest.fixture(scope="module")
def run_a(inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("out_a")
    proc = _run(inputs, out)
    assert proc.returncode == 0, proc.stderr
    return out / "views" / FOLDER


# разводки внутри квартир (А4, v12): в синтетике нет УГО приборов и стояков К1 во всех квартирах
A4_ISSUES = {
    "fixtures_by_room_type",
    "k1_apt_long_run",
    "k1_apt_no_riser",
    "k1_apt_slope_insufficient",
    "water_apt_not_fed",
}
INFO_ISSUES = {
    "heat_ov_shafts_unused",
    "risers_registry_missing",
    "riser_shaft_overfill",  # справка: стояки не помещаются в контур шахты по габаритам
    "route_vertical_clash",  # справка: зазоры по высоте между системами (checks.vertical_clearance)
    "water_transit_living_room",  # справка: СП 30.13330.2020 п. 8.13
    "vent_duct_crossing",  # воздуховоды разных сетей на одной отметке: на синтетике допускаются
    "slab_thickness_assumed",
    "ceiling_height_assumed",  # v16.6: потолок не передан - допущение 2700, проверяется отдельно
    *A4_ISSUES,
    "ac_source_not_found",  # на плане нет технической ниши: фреон не строится
}  # справка, не замечание: проверяется отдельно


def _load_candidate(path: Path, keep_info: bool = False) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    if not keep_info:
        data["issues"] = [i for i in data["issues"] if i["code"] not in INFO_ISSUES]
    return data


@pytest.fixture(scope="module")
def candidate(run_a: Path) -> dict[str, object]:
    return _load_candidate(run_a / "candidate.json", keep_info=True)


def test_outputs_exist(run_a: Path) -> None:
    for name in ("mep_routes.dxf", "preview.json", "candidate.json", "routes3d.json"):
        assert (run_a / name).is_file(), name


def _routes3d(out: Path) -> dict[str, Any]:
    data = json.loads((out / "routes3d.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_routes3d_matches_dxf_polylines(run_a: Path) -> None:
    """routes3d.json: те же 3D-полилинии слоёв трасс и стояков, что в DXF, Z - от отметки этажа."""
    data = _routes3d(run_a)
    assert list(data) == [
        "schema",
        "frame",
        "floor_elevation_mm",
        "floor_height_mm",
        "slab_bottom_mm",
        "ceiling_mm",
        "polylines",
        "elements",
    ]
    assert data["schema"] == "cad_mep_routes3d.v2" and data["frame"] == "view_dxf_mm"
    assert (data["floor_elevation_mm"], data["floor_height_mm"]) == (ELEVATION, HEIGHT)
    assert (data["slab_bottom_mm"], data["ceiling_mm"]) == (SLAB_BOTTOM, CEILING)
    polylines = data["polylines"]
    doc = readfile(str(run_a / "mep_routes.dxf"))
    in_dxf = [
        e for e in doc.modelspace() if isinstance(e, Polyline) and e.dxf.layer in ROUTE_LAYERS
    ]
    assert len(polylines) == len(in_dxf) > 20
    for row, e in zip(polylines, in_dxf, strict=True):  # порядок как в DXF
        assert row["layer"] == e.dxf.layer
        pts = [(round(p[0]), round(p[1]), round(p[2]) - ELEVATION) for p in e.points()]
        assert [tuple(p) for p in row["pts"]] == pts
        assert all(isinstance(v, int) for p in row["pts"] for v in p)


def _z_by_layer(out: Path) -> dict[str, set[int]]:
    by_layer: dict[str, set[int]] = {}
    for row in _routes3d(out)["polylines"]:
        by_layer.setdefault(row["layer"], set()).update(p[2] for p in row["pts"])
    return by_layer


def test_routes3d_heights_follow_params(run_a: Path) -> None:
    params = load_params(None)
    assert params.num("z_heat_mm") == -55  # ось в стяжке, ниже чистого пола
    z_heat = round(params.num("z_heat_mm"))
    by_layer = _z_by_layer(run_a)
    assert by_layer["M-OV-T1"] >= {z_heat} and min(by_layer["M-OV-T1"]) >= -100  # не ниже плиты
    assert TIER2 in by_layer["M-PT-AUP"] and TIER1 not in by_layer["M-PT-AUP"]
    for layer in ("M-PT-VPV", "M-VK-V1", "M-VK-T3", "M-VK-T4"):
        assert (TIER2 if layer == "M-PT-VPV" else TIER1) in by_layer[layer], layer
    for layer in ("M-PT-VPV", "M-VK-T4"):  # вода В1/Т3 в квартире — на 100 мм под плитой (ceiling)
        assert (TIER1 if layer == "M-PT-VPV" else TIER2) not in by_layer[layer], layer
    assert 1000 not in by_layer["M-VK-V1"] and 1000 not in by_layer["M-VK-T3"]  # нет сброса к узлу
    assert max(max(zs) for zs in by_layer.values()) <= HEIGHT


def test_slab_thickness_shifts_tiers(inputs: dict[str, Path], run_a: Path, tmp_path: Path) -> None:
    proc = _run(inputs, tmp_path / "out", slab=240)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "out" / "views" / FOLDER
    by_layer = _z_by_layer(out)
    assert TIER2 - 40 in by_layer["M-PT-AUP"]
    assert TIER1 - 40 in by_layer["M-VK-T4"] and TIER2 - 40 in by_layer["M-PT-VPV"]
    assert by_layer["M-OV-T1"] >= {-55}  # отопление в стяжке не сдвигается
    assert _routes3d(out)["slab_bottom_mm"] == SLAB_BOTTOM - 40
    data = json.loads((out / "candidate.json").read_text(encoding="utf-8"))
    assert "slab_thickness_assumed" not in [i["code"] for i in data["issues"]]
    elev = data["elevation"]
    assert elev["slab_thickness_mm"] == {"value": 240, "source": "operator"}
    # без аргумента толщина принимается по умолчанию, и об этом сказано
    base = json.loads((run_a / "candidate.json").read_text(encoding="utf-8"))
    issue = next(i for i in base["issues"] if i["code"] == "slab_thickness_assumed")
    assert "200 мм" in issue["message"]
    assert base["elevation"]["slab_thickness_mm"] == {"value": 200, "source": "assumed"}


def test_clear_height_gives_same_tiers(
    inputs: dict[str, Path], run_a: Path, tmp_path: Path
) -> None:
    """Чистая высота 3000 по разрезу = плита 200 и пол 100 при высоте 3300: те же ярусы."""
    proc = _run(inputs, tmp_path / "out", clear=3000)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "out" / "views" / FOLDER
    assert _z_by_layer(out) == _z_by_layer(run_a)
    assert _routes3d(out)["slab_bottom_mm"] == SLAB_BOTTOM
    data = json.loads((out / "candidate.json").read_text(encoding="utf-8"))
    assert "slab_thickness_assumed" not in [i["code"] for i in data["issues"]]
    elev = data["elevation"]
    assert elev["slab_thickness_mm"] == {"value": None, "source": "section"}
    assert elev["floor_finish_mm"] is None
    assert elev["clear_height_mm"] == {"value": 3000, "source": "section"}
    assert elev["slab_bottom_mm"] == ELEVATION + SLAB_BOTTOM
    assert (elev["tier1_mm"], elev["tier2_mm"]) == (ELEVATION + TIER1, ELEVATION + TIER2)
    # без аргумента чистая высота выводится из высоты этажа, плиты и пола
    base = json.loads((run_a / "candidate.json").read_text(encoding="utf-8"))
    assert base["elevation"]["clear_height_mm"] == {"value": 3000, "source": "derived"}


def test_clear_height_with_slab_conflicts(inputs: dict[str, Path], tmp_path: Path) -> None:
    proc = _run(inputs, tmp_path, slab=200, clear=3000)
    assert proc.returncode == 2
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "levels_conflict"


@pytest.mark.parametrize("clear", [1499, 6001, 0, -3000])
def test_clear_height_out_of_range(inputs: dict[str, Path], tmp_path: Path, clear: int) -> None:
    proc = _run(inputs, tmp_path, clear=clear)
    assert proc.returncode == 2
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "clear_height_invalid"


def test_candidate_elevation_levels(candidate: dict[str, object]) -> None:
    elev = candidate["elevation"]
    assert isinstance(elev, dict)
    assert elev["floor_finish_mm"] == 100
    assert elev["slab_bottom_mm"] == ELEVATION + SLAB_BOTTOM
    assert elev["ceiling_mm"] == ELEVATION + CEILING
    assert elev["tier1_mm"] == ELEVATION + TIER1
    assert elev["tier2_mm"] == ELEVATION + TIER2
    levels = elev["levels_mm"]
    assert isinstance(levels, dict)
    assert levels["ceiling_m"] == ELEVATION + TIER1  # прежнее поле: ярус 1 (вода)
    assert levels["heating_m"] == ELEVATION - 55
    assert levels["meter_m"] == ELEVATION + TIER1  # узел учёта — за потолком коридора


@pytest.mark.parametrize("slab", [99, 601, 0, -200])
def test_slab_thickness_out_of_range(inputs: dict[str, Path], tmp_path: Path, slab: int) -> None:
    proc = _run(inputs, tmp_path, slab=slab)
    assert proc.returncode == 2
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "slab_thickness_invalid"


def test_low_floor_height_reports_ceiling_space(inputs: dict[str, Path], tmp_path: Path) -> None:
    proc = _run(inputs, tmp_path / "out", elevation=ELEVATION, height=2900, slab=200)
    assert proc.returncode == 0, proc.stderr
    issues = _candidate_of(tmp_path / "out")["issues"]
    assert isinstance(issues, list)
    found = [i for i in issues if i["code"] == "ceiling_space_insufficient"]
    assert len(found) == 1
    # низ плиты 2600 от пола, потолок 2700, ярусы 2525 и 2400
    for number in ("2600", "2700", "2525", "2400"):
        assert number in found[0]["message"]


def test_normal_height_has_room_above_ceiling(candidate: dict[str, object]) -> None:
    issues = candidate["issues"]
    assert isinstance(issues, list)
    assert "ceiling_space_insufficient" not in [i["code"] for i in issues]


def test_dxf_layers_and_audit(run_a: Path) -> None:
    doc = readfile(str(run_a / "mep_routes.dxf"))
    assert not doc.audit().errors
    names = {layer.dxf.name for layer in doc.layers}
    for required in [*ROUTE_LAYERS, "M-NODE", "M-RISER", "A-WALL"]:
        assert required in names, required
    polylines = [e for e in doc.modelspace() if isinstance(e, Polyline)]
    used = {e.dxf.layer for e in polylines}
    assert set(ROUTE_LAYERS) <= used
    # Z абсолютные: отопление в стяжке, ниже отметки чистого пола
    heat_z = {round(p[2]) for e in polylines if e.dxf.layer == "M-OV-T1" for p in e.points()}
    assert ELEVATION - 55 in heat_z


def test_routes_do_not_cross_walls(run_a: Path, floor: synth.Floor) -> None:
    """Вне окрестности шахт (выход через их стену) трассы не заходят в стены."""
    walls = unary_union(synth.wall_union_polys(floor)).buffer(-30)
    shafts = unary_union(synth.shaft_inner_boxes(floor)).buffer(500)
    doc = readfile(str(run_a / "mep_routes.dxf"))
    checked = 0
    for e in (e for e in doc.modelspace() if isinstance(e, Polyline)):
        if e.dxf.layer not in ROUTE_LAYERS:
            continue
        pts = [(p[0], p[1]) for p in e.points()]
        if len(set(pts)) < 2:
            continue  # вертикальный стояк
        inside = LineString(pts).difference(shafts).intersection(walls)
        assert inside.length < 1.0, (e.dxf.layer, inside.wkt)
        checked += 1
    assert checked > 20


def test_every_apartment_has_entries(candidate: dict[str, object]) -> None:
    apts = candidate["apartments"]
    assert isinstance(apts, list) and len(apts) == 4
    for a in apts:
        assert a["entry_door"], a["number"]
        assert a["heat"]["shaft"], a["number"]
        assert a["water"]["shaft"], a["number"]
        assert a["lengths_own_lines"]["heating"]["plan_m"] > 0
        assert len(a["heat"]["devices"]) == 4  # спальня и кухня, по два модуля остекления
    assert sorted(a["number"] for a in apts) == ["Кв 1011", "Кв 1012", "Кв 1013", "Кв 1014"]


def test_candidate_content(candidate: dict[str, object], inputs: dict[str, Path]) -> None:
    assert candidate["schema"] == "quantor.cad_mep.candidate.v1"
    prov = candidate["provenance"]
    assert isinstance(prov, dict)
    assert prov["generator_version"] == GENERATOR_VERSION == "cad_mep.v16.13"
    assert prov["pdf_sha256"] == _sha(inputs["pdf"])
    assert prov["view_dxf_sha256"] == _sha(inputs["dxf"])
    params = load_params(None)
    assert prov["params_sha256"] == params.sha256
    assert params.sha256 == canonical_sha256(json.loads((ROOT / "params" / "v1.json").read_text()))
    assert prov["approval_id"] is None
    elevation = candidate["elevation"]
    assert isinstance(elevation, dict)
    # без ручного ввода: отметка - из заголовка плана, высота - по соседним этажам
    assert elevation["floor_elevation_mm"] == {"value": ELEVATION, "source": "observed"}
    assert elevation["floor_height_mm"] == {"value": HEIGHT, "source": "derived"}
    assert elevation["sheet_marks_mm"] == [ELEVATION]
    assert prov["floor_elevation"] == {
        "value_mm": ELEVATION,
        "source": "observed",
        "evidence": f'стр. 1: "{synth.PLAN_TITLE}"',
    }
    assert prov["floor_height"] == {
        "value_mm": HEIGHT,
        "source": "derived",
        "evidence": "стр. 1 +47,600 → стр. 2 +50,900",
    }
    # замечаний нет, только справки: шахты ОВ шкафом не используются, реестра стояков нет,
    # технической ниши на плане нет
    issues = candidate["issues"]
    assert isinstance(issues, list)
    assert [i["code"] for i in issues if i["code"] not in A4_ISSUES] == [
        "heat_ov_shafts_unused",
        "risers_registry_missing",
        "ac_source_not_found",
        "riser_shaft_overfill",
        "slab_thickness_assumed",
        "ceiling_height_assumed",
        "route_vertical_clash",
    ]
    assert checks_topology_ok(candidate)
    assert isinstance(candidate["assumptions"], list) and candidate["assumptions"]
    routes = candidate["routes"]
    assert isinstance(routes, dict)
    for system in ("heating", "fire", "water", "sewer"):
        assert routes["by_system"][system]["len3d_m"] > 0, system
    checks = candidate["checks"]
    assert isinstance(checks, dict)
    assert checks["tie_pdf_to_dxf"]["passed"]
    assert checks["no_wall_crossing"]["passed"]
    assert checks["apartments_count"]["passed"]
    assert checks["each_apt_has_heat_and_water"] == {
        "passed": True,
        "apartments_without_shaft": [],
        "heated_rooms_without_device": [],
    }
    assert checks["heat_beams_are_trees"]["passed"]
    assert checks["aup_coverage"]["passed"]
    assert checks["dxf"]["audit_errors"] == 0
    # шахты: ОВ x2, ВК в МОП, ВК в квартире (канализация), ПК x2
    shafts = candidate["shafts"]
    assert isinstance(shafts, list)
    by_key = {(tuple(s["systems"]), s["place"]) for s in shafts}
    assert {(("ОВ",), "mop"), (("ВК",), "mop"), (("ВК",), "apartment"), (("ПК",), "mop")} <= by_key
    # помещения сверены с экспликацией
    rooms = candidate["rooms"]
    assert isinstance(rooms, list) and len(rooms) == 17
    assert all(r["comp"] is not None and abs(r["delta_pct"]) < 10 for r in rooms), rooms


def checks_topology_ok(candidate: dict[str, object]) -> bool:
    checks = candidate["checks"]
    assert isinstance(checks, dict)
    topo = checks["route_topology"]
    return bool(topo["passed"]) and topo["dangling_ends"] == 0 and topo["same_layer_crossings"] == 0


def test_candidate_has_route_topology(candidate: dict[str, object]) -> None:
    topo = candidate["topology"]
    assert isinstance(topo, dict)
    assert set(topo) == {"layers", "systems", "totals"}
    assert set(topo["layers"]) <= set(ROUTE_LAYERS)
    assert {"lines", "length_m", "ends", "dangling", "same_layer_crossings"} <= set(topo["totals"])
    for info in topo["layers"].values():
        assert {"dangling_samples", "crossing_samples", "branch_ends"} <= set(info)
    checks = candidate["checks"]
    assert isinstance(checks, dict)
    assert checks["route_topology"]["dangling_ends"] == topo["totals"]["dangling"]


def test_preview_same_frame(run_a: Path, inputs: dict[str, Path]) -> None:
    preview = json.loads((run_a / "preview.json").read_text(encoding="utf-8"))
    parent = json.loads(inputs["preview"].read_text(encoding="utf-8"))
    assert preview["schema"] == "quantor.cad_engine.preview.v1"
    assert preview["units"] == "mm"
    assert preview["bbox"] == parent["bbox"]
    assert preview["dxf_sha256"] == _sha(run_a / "mep_routes.dxf")
    x0, y0, x1, y1 = parent["bbox"]
    layers = preview["layers"]
    assert {"M-NODE", "M-RISER", "M-OV-T1"} <= set(layers)
    n_points = 0
    for path in preview["paths"]:
        pts = path["points"]
        assert len(pts) % 2 == 0
        assert layers[path["layer"]] in {*ROUTE_LAYERS, "M-NODE", "M-RISER", *SAN_LAYERS.values()}
        if layers[path["layer"]] in ("M-NODE", "M-RISER", *SAN_LAYERS.values()):
            assert path["closed"] is True
        for x, y in zip(pts[0::2], pts[1::2], strict=True):
            assert x0 <= x <= x1 and y0 <= y <= y1
        n_points += len(pts) // 2
    assert preview["points"] == n_points


def test_deterministic(
    inputs: dict[str, Path], run_a: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("out_b")
    proc = _run(inputs, out)
    assert proc.returncode == 0, proc.stderr
    b = out / "views" / FOLDER
    for name in ("mep_routes.dxf", "candidate.json", "preview.json", "routes3d.json"):
        assert _sha(run_a / name) == _sha(b / name), name


def _candidate_of(out: Path) -> dict[str, object]:
    return _load_candidate(out / "views" / FOLDER / "candidate.json")


def _ceiling_of(data: dict[str, object]) -> object:
    elevation = data["elevation"]
    assert isinstance(elevation, dict)
    return elevation["ceiling_height_mm"]


def test_ceiling_without_project_value_is_assumed_with_issue(
    candidate: dict[str, object],
) -> None:
    """v16.6: без --ceiling-height-mm потолок 2700 из params, источник assumed, есть замечание."""
    assert _ceiling_of(candidate) == {"value": 2700.0, "source": "assumed"}
    issues = candidate["issues"]
    assert isinstance(issues, list)
    assert "ceiling_height_assumed" in {i["code"] for i in issues}


def test_ceiling_from_project_has_no_issue(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("out_ceiling")
    proc = _run(inputs, out, ceiling=2900)
    assert proc.returncode == 0, proc.stderr
    data = _load_candidate(out / "views" / FOLDER / "candidate.json", keep_info=True)
    assert _ceiling_of(data) == {"value": 2900.0, "source": "project"}
    issues = data["issues"]
    assert isinstance(issues, list)
    assert "ceiling_height_assumed" not in {i["code"] for i in issues}


def test_ceiling_out_of_limits_is_input_error(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    proc = _run(inputs, tmp_path_factory.mktemp("out_ceiling_bad"), ceiling=1500)
    assert proc.returncode == 2
    assert json.loads(proc.stderr.strip().splitlines()[-1])["code"] == "ceiling_height_invalid"


def test_elevation_mismatch_is_issue(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("out_elev")
    proc = _run(inputs, out, elevation=40000)
    assert proc.returncode == 0, proc.stderr
    data = _candidate_of(out)
    issues = data["issues"]
    assert isinstance(issues, list)
    assert [i["code"] for i in issues] == ["elevation_mismatch"]
    assert "+40,000" in issues[0]["message"] and "+47,600" in issues[0]["message"]
    prov = data["provenance"]
    assert isinstance(prov, dict)
    assert prov["floor_elevation"]["source"] == "operator"
    assert prov["floor_elevation"]["value_mm"] == 40000
    assert prov["floor_height"]["source"] == "derived"


def test_manual_values_equal_to_document_have_no_issues(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("out_manual")
    proc = _run(inputs, out, elevation=ELEVATION, height=HEIGHT)
    assert proc.returncode == 0, proc.stderr
    data = _candidate_of(out)
    assert data["issues"] == []
    prov = data["provenance"]
    assert isinstance(prov, dict)
    assert prov["floor_height"] == {
        "value_mm": HEIGHT,
        "source": "operator",
        "evidence": "введено вручную",
    }


def test_height_mismatch_is_issue(
    inputs: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("out_height")
    proc = _run(inputs, out, height=3000)
    assert proc.returncode == 0, proc.stderr
    issues = _candidate_of(out)["issues"]
    assert isinstance(issues, list)
    # высота 3000: низ плиты 2700 от пола — под потолком 2700 места нет, это тоже замечание
    assert [i["code"] for i in issues] == [
        "floor_height_mismatch",
        "ceiling_space_insufficient",
        "duct_below_ceiling",
        "duct_below_ceiling",
    ]


def test_no_title_asks_for_manual_elevation(tmp_path: Path) -> None:
    files = synth.write_inputs(synth.build_floor(), tmp_path / "in", None, ())
    proc = _run(files, tmp_path / "out")
    assert proc.returncode == 2
    err = _error(proc)
    assert err["code"] == "elevation_not_found"
    assert "вручную" in err["message"]
    assert not (tmp_path / "out" / "views").exists()
    # отметку ввели, высоты в документации нет - просим высоту
    proc = _run(files, tmp_path / "out2", elevation=ELEVATION)
    assert proc.returncode == 2
    assert _error(proc)["code"] == "floor_height_not_found"
    # обе введены - документация не нужна
    proc = _run(files, tmp_path / "out3", elevation=ELEVATION, height=HEIGHT)
    assert proc.returncode == 0, proc.stderr


def _error(proc: subprocess.CompletedProcess[str]) -> dict[str, str]:
    line = proc.stderr.strip().splitlines()[-1]
    data = json.loads(line)
    assert set(data) == {"code", "message"}
    return {"code": str(data["code"]), "message": str(data["message"])}


def test_page_out_of_range(inputs: dict[str, Path], tmp_path: Path) -> None:
    proc = _run(inputs, tmp_path, page_index=5, elevation=ELEVATION, height=HEIGHT)
    assert proc.returncode == 2
    assert _error(proc)["code"] == "page_out_of_range"


def test_height_out_of_range(inputs: dict[str, Path], tmp_path: Path) -> None:
    proc = _run(inputs, tmp_path, elevation=ELEVATION, height=1500)
    assert proc.returncode == 2
    assert _error(proc)["code"] == "height_invalid"


def test_frame_mismatch(inputs: dict[str, Path], tmp_path: Path) -> None:
    wrong = tmp_path / "scale_wrong.json"
    wrong.write_text(json.dumps({"scale_used_for_geometry": synth.SCALE * 1.04}), encoding="utf-8")
    proc = _run(inputs, tmp_path / "out", scale=wrong, elevation=ELEVATION, height=HEIGHT)
    assert proc.returncode == 2
    assert _error(proc)["code"] == "frame_mismatch"


def test_missing_scale_value(inputs: dict[str, Path], tmp_path: Path) -> None:
    bad = tmp_path / "scale_bad.json"
    bad.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
    proc = _run(inputs, tmp_path / "out", scale=bad, elevation=ELEVATION, height=HEIGHT)
    assert proc.returncode == 2
    assert _error(proc)["code"] == "scale_invalid"


@pytest.mark.parametrize(
    ("wall_layer", "issue_codes", "has_underlay"),
    [
        # движок с 2026.11.10 переименовал слой контуров стен: имя есть в параметрах
        (synth.WALL_LAYER_AUX, [], True),
        # имени нет в параметрах: привязка по всем полилиниям DXF и замечание
        ("XX_НОВОЕ_ИМЯ_СТЕН", ["dxf_wall_layers_unknown"], False),
    ],
)
def test_wall_layer_names_of_other_engine_versions(
    floor: synth.Floor, tmp_path: Path, wall_layer: str, issue_codes: list[str], has_underlay: bool
) -> None:
    files = synth.write_inputs(floor, tmp_path / "in", wall_layer=wall_layer)
    proc = _run(files, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    data = _candidate_of(tmp_path / "out")
    issues = data["issues"]
    assert isinstance(issues, list)
    assert [i["code"] for i in issues] == issue_codes
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["tie_pdf_to_dxf"]["passed"]
    assert checks["tie_pdf_to_dxf"]["err_median_mm"] < 1.0
    assert (checks["dxf"]["wall_entities_view"] > 0) is has_underlay
    routes = data["routes"]
    assert isinstance(routes, dict)
    assert routes["by_system"]["heating"]["len3d_m"] > 0


def test_no_shafts_means_exit_3(tmp_path: Path) -> None:
    bare = synth.build_floor(with_shafts=False)
    files = synth.write_inputs(bare, tmp_path / "in")
    proc = _run(files, tmp_path / "out")
    assert proc.returncode == 3, proc.stderr
    assert _error(proc)["code"] == "routes_not_built"
    assert not (tmp_path / "out" / "views").exists()


def test_params_file_is_complete() -> None:
    raw = json.loads((ROOT / "params" / "v1.json").read_text(encoding="utf-8"))
    for name, entry in raw.items():
        assert set(entry) == {"value", "unit", "source", "note"}, name
        assert entry["source"] in {"observed", "derived", "assumed", "algorithm"}, name


# ---------- приборы по модулям остекления, комнаты без марок, лучи-деревья, АУП (cad_mep.v3)


def _apartments(data: dict[str, object]) -> dict[str, dict[str, object]]:
    apts = data["apartments"]
    assert isinstance(apts, list)
    return {a["number"]: a for a in apts}


def _heat(apartment: dict[str, object]) -> dict[str, list[dict[str, object]]]:
    """Раздел отопления квартиры: списки комнат и приборов."""
    heat = apartment["heat"]
    assert isinstance(heat, dict)
    return {"rooms": list(heat["rooms"]), "devices": list(heat["devices"])}


def _heat_counts(apartment: dict[str, object]) -> tuple[int, int, int]:
    """(отапливаемых комнат, из них с приборами, приборов)."""
    heat = apartment["heat"]
    assert isinstance(heat, dict)
    return (heat["heated_rooms"], heat["rooms_with_devices"], heat["devices_count"])


def _issue_codes(data: dict[str, object]) -> list[str]:
    issues = data["issues"]
    assert isinstance(issues, list)
    return [i["code"] for i in issues]


def _variant(tmp_path: Path, floor: synth.Floor) -> dict[str, object]:
    files = synth.write_inputs(floor, tmp_path / "in")
    proc = _run(files, tmp_path / "out")
    assert proc.returncode == 0, proc.stderr
    return _candidate_of(tmp_path / "out")


def _no_loops(dxf: Path) -> None:
    """Подача и обратка всего этажа не образуют замкнутых контуров."""
    doc = readfile(str(dxf))
    for layer in ("M-OV-T1", "M-OV-T2"):
        lines = []
        for e in (e for e in doc.modelspace() if isinstance(e, Polyline)):
            pts = [(p[0], p[1]) for p in e.points()]
            if e.dxf.layer == layer and len(set(pts)) > 1:
                lines.append(LineString(pts))
        assert lines
        assert sum(face.area for face in polygonize(unary_union(lines))) < 100.0, layer


def _axis_mid(d: dict[str, object]) -> tuple[float, float]:
    """Середина оси прибора в мм здания (device_dxf_mm — узел подключения)."""
    axis = d["axis_dxf_mm"]
    assert isinstance(axis, list) and len(axis) >= 2
    (x0, y0), (x1, y1) = axis[0], axis[-1]
    return ((x0 + x1) / 2 - synth.SHIFT[0], (y0 + y1) / 2 - synth.SHIFT[1])


def test_device_on_every_glazing_module(candidate: dict[str, object], run_a: Path) -> None:
    """Фасад с простенками через 3 м: на каждом участке остекления — один прибор по центру окна,
    вдоль окна, длиной проём − 50 мм вниз до 100 мм (v16)."""
    spans = synth.glazing_spans()
    seen: Counter[tuple[bool, int]] = Counter()
    for number, a in _apartments(candidate).items():
        heat = a["heat"]
        assert isinstance(heat, dict)
        assert _heat_counts(a) == (2, 2, 4), number
        assert Counter(d["room_id"] for d in heat["devices"]).most_common() == [
            (r["room_id"], 2) for r in heat["rooms"]
        ]
        assert all(r["status"] == "ok" and r["placed_by"] == "label" for r in heat["rooms"])
        for d in heat["devices"]:
            x, y = _axis_mid(d)
            axis = d["axis_dxf_mm"]
            assert isinstance(axis, list)
            assert abs(axis[0][1] - axis[-1][1]) < 1  # ось вдоль продольного фасада
            north = y > synth.H / 2
            k = next(i for i, (a0, a1) in enumerate(spans) if a0 < x < a1)  # не у простенка
            seen[(north, k)] += 1
            # линия приборов — 650 мм от наружной грани (полоса фасада 450 + отступ 200)
            assert min(y, synth.H - y) == pytest.approx(650, abs=50)
            assert d["modules_assumed"] is False
            assert d["path_from_collector_m"] > 0
            # кухня юго-западной квартиры: модуль укорочен коробом стояка, прибор сдвинут
            if not (number == "Кв 1011" and k == 3):
                assert x == pytest.approx(sum(spans[k]) / 2, abs=100), (number, k)
                span = spans[k][1] - spans[k][0]
                assert d["length_mm"] == pytest.approx((span - 50) // 100 * 100, abs=100)
    assert seen == Counter({(north, k): 1 for north in (False, True) for k in range(len(spans))})
    _no_loops(run_a / "mep_routes.dxf")


def test_solid_facade_assumes_module_pitch(tmp_path: Path) -> None:
    """Остекление не найдено (сплошная стена): v16 — один прибор по стене на её длину."""
    data = _variant(tmp_path, synth.build_floor(glazing=False))
    assert set(_issue_codes(data)) == {"glazing_modules_assumed"}
    assert len(_issue_codes(data)) == 8  # спальня и кухня каждой из четырёх квартир
    for a in _apartments(data).values():
        assert _heat_counts(a) == (2, 2, 2)  # по одному прибору на комнату
        assert all(d["modules_assumed"] for d in _heat(a)["devices"])
        lengths = [d["length_mm"] for d in _heat(a)["devices"]]
        assert all(isinstance(v, int) and 600 <= v <= 6000 for v in lengths)
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["each_apt_has_heat_and_water"]["passed"]


def test_rooms_without_labels_are_assigned_by_area(tmp_path: Path) -> None:
    """Марок трёх комнат на плане нет: кухня за дверью, спальня без двери, кухня без стены
    с прихожей. Все три находятся по остатку площади и получают приборы."""
    floor = synth.build_floor(closed_bedroom=2, open_kitchen=3)
    synth.drop_labels(floor, {"1-1/3", "1-2/1", "1-3/3"})
    data = _variant(tmp_path, floor)
    issues = data["issues"]
    assert isinstance(issues, list)
    assert [i["code"] for i in issues] == ["room_assigned_by_area"] * 3
    text = {i["apartment"]: i["message"] for i in issues}
    assert "1-1/3 Кухня" in text["Кв 1011"] and "14,35 м²" in text["Кв 1011"]
    assert "без двери" in text["Кв 1012"] and "24,15 м²" in text["Кв 1012"]
    assert "общее с 1-3/2" in text["Кв 1013"]
    rooms = data["rooms"]
    assert isinstance(rooms, list)
    by_id = {r["room_id"]: r for r in rooms}
    for rid in ("1-1/3", "1-2/1", "1-3/3"):
        assert by_id[rid]["assigned_by_area"] and by_id[rid]["plan_labels"] == 0
        assert by_id[rid]["comp"] is not None
    assert sum(1 for r in rooms if r["assigned_by_area"]) == 3
    # кухня без стены с прихожей: одно помещение, наружная стена принадлежит кухне
    assert by_id["1-3/3"]["comp"] == by_id["1-3/2"]["comp"]
    apts = _apartments(data)
    for number, a in apts.items():
        assert _heat_counts(a) == (2, 2, 4), number
    by_area = [
        str(r["room_id"])
        for a in apts.values()
        for r in _heat(a)["rooms"]
        if r["placed_by"] == "area"
    ]
    assert sorted(by_area) == ["1-1/3", "1-2/1", "1-3/3"]
    # спальня без двери присоединена к своей квартире, к ней проложен проход
    assert apts["Кв 1012"]["detached_groups"]
    openings = data["virtual_openings"]
    assert isinstance(openings, list) and len(openings) == 1
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["rooms_count"]["missing_ids"] == []
    assert checks["rooms_count"]["assigned_by_area"] == ["1-1/3", "1-2/1", "1-3/3"]
    assert checks["each_apt_has_heat_and_water"]["passed"]
    assert checks["heat_beams_are_trees"] == {
        "passed": True,
        "apartments_not_tree": [],
        "loops_area_m2": 0.0,
        "points_in_other_apartments": 0,
    }
    assert checks["no_wall_crossing"]["passed"]
    _no_loops(tmp_path / "out" / "views" / FOLDER / "mep_routes.dxf")


def test_heated_room_criterion_and_completeness(tmp_path: Path) -> None:
    """Названия вне списков и комната, которой нет на плане: замечания и FAIL проверки полноты."""
    floor = synth.build_floor()
    rename = {"1-3/1": "Кладовая", "1-4/3": "Игровая"}
    # площадь кухни 1-1/3 в экспликации не сходится с планом: по площади её не найти
    floor.expl = [
        (rid, rename.get(rid, name), 30.0 if rid == "1-1/3" else area)
        for rid, name, area in floor.expl
    ]
    synth.drop_labels(floor, {"1-1/3"})
    data = _variant(tmp_path, floor)
    issues = data["issues"]
    assert isinstance(issues, list)
    by_code: dict[str, list[str]] = {}
    for i in issues:
        by_code.setdefault(i["code"], []).append(i["message"])
    assert sorted(by_code) == ["heated_room_without_device", "room_heating_assumed"]
    # помещение без марки с остеклением и «Игровая» приняты отапливаемыми
    assert len(by_code["room_heating_assumed"]) == 2
    assert any("Игровая" in m for m in by_code["room_heating_assumed"])
    assert any("без названия" in m for m in by_code["room_heating_assumed"])
    assert len(by_code["heated_room_without_device"]) == 1
    assert "1-1/3 Кухня" in by_code["heated_room_without_device"][0]
    apts = _apartments(data)
    assert {n: _heat_counts(a) for n, a in apts.items()} == {
        "Кв 1011": (3, 2, 4),  # спальня, кухня без прибора и помещение без марки
        "Кв 1012": (2, 2, 4),
        "Кв 1013": (1, 1, 2),  # «Кладовая» — исключение: без прибора и без замечания
        "Кв 1014": (2, 2, 4),
    }
    status = {r["room_id"]: (r["heating"], r["status"]) for r in _heat(apts["Кв 1011"])["rooms"]}
    assert status["1-1/3"] == ("listed", "not_on_plan")
    assert ("assumed", "ok") in status.values()
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["each_apt_has_heat_and_water"] == {
        "passed": False,
        "apartments_without_shaft": [],
        "heated_rooms_without_device": ["Кв 1011: 1-1/3"],
    }


def test_niche_open_to_heated_room_needs_no_device(tmp_path: Path) -> None:
    """Ниша без окна в общем помещении с кухней — без прибора, с замечанием; глухая — FAIL."""
    floor = synth.build_floor(wet=False)  # номер 1-1/4 нужен под нишу
    # Кв 1011: ниша в помещении кухни, марка дальше от фасада, чем марка кухни
    floor.labels.append(("1-1/4", 9000.0, 2600.0))
    floor.expl.append(("1-1/4", "Кухня-ниша", 3.0))
    # Кв 1012: отапливаемая комната за дверью без наружной стены
    floor.expl = [
        (rid, "Кухня-ниша" if rid == "1-2/2" else name, area) for rid, name, area in floor.expl
    ]
    data = _variant(tmp_path, floor)
    issues = data["issues"]
    assert isinstance(issues, list)
    by_code: dict[str, list[str]] = {}
    for i in issues:
        if i["code"] != "collector_fallback_entry":  # без санузлов коллектор у входа
            by_code.setdefault(i["code"], []).append(i["message"])
    assert sorted(by_code) == ["heated_room_without_device", "room_heated_by_adjacent"]
    assert by_code["room_heated_by_adjacent"] == [
        "Кв 1011: 1-1/4 Кухня-ниша — своего остекления нет, открыта в 1-1/3: прибор не "
        "ставится, обогрев от соседних приборов"
    ]
    assert len(by_code["heated_room_without_device"]) == 1
    assert "1-2/2 Кухня-ниша" in by_code["heated_room_without_device"][0]
    assert "нет наружной стены" in by_code["heated_room_without_device"][0]
    apts = _apartments(data)
    assert _heat_counts(apts["Кв 1011"]) == (3, 2, 4)
    status = {r["room_id"]: r["status"] for r in _heat(apts["Кв 1011"])["rooms"]}
    assert status["1-1/4"] == "heated_by_adjacent"
    by_id = {r["room_id"]: r for r in _heat(apts["Кв 1011"])["rooms"]}
    assert by_id["1-1/4"]["comp"] == by_id["1-1/3"]["comp"]
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["each_apt_has_heat_and_water"] == {
        "passed": False,
        "apartments_without_shaft": [],
        "heated_rooms_without_device": ["Кв 1012: 1-2/2"],
    }


def test_aup_branch_skips_lift_hall(tmp_path: Path) -> None:
    """Лифтовой холл за дверью в торце коридора без АУП (ПБ1 п. 11.5.3): в покрытии только коридор."""
    data = _variant(tmp_path, synth.build_floor(hall=True))
    assert data["issues"] == []
    checks = data["checks"]
    assert isinstance(checks, dict)
    cover = checks["aup_coverage"]
    assert cover["passed"]
    rooms = {tuple(r["names"]): r for r in cover["rooms"]}
    assert set(rooms) == {("Коридор",)}
    assert all(r["covered_share"] >= cover["min_share"] for r in rooms.values())
    routes = data["routes"]
    assert isinstance(routes, dict)
    assert routes["fire"]["aup_coverage"] == cover["rooms"]
    # линия АУП в холл не заходит
    doc = readfile(str(tmp_path / "out" / "views" / FOLDER / "mep_routes.dxf"))
    xs = [
        p[0] - synth.SHIFT[0]
        for e in doc.modelspace()
        if isinstance(e, Polyline) and e.dxf.layer == "M-PT-AUP"
        for p in e.points()
    ]
    assert min(xs) > synth.HALL_X


def test_aup_low_coverage_is_reported(inputs: dict[str, Path], tmp_path: Path) -> None:
    """Ветка не проложена (дальних точек с таким отступом от стен нет): покрытие 0 и замечания."""
    raw = json.loads((ROOT / "params" / "v1.json").read_text(encoding="utf-8"))
    raw["aup_end_clearance_mm"]["value"] = 5000
    custom = tmp_path / "params.json"
    custom.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    proc = _run(inputs, tmp_path / "out", params=custom)
    assert proc.returncode == 0, proc.stderr
    data = _candidate_of(tmp_path / "out")
    assert _issue_codes(data) == ["fire_aup_no_ends", "aup_coverage_low"]
    checks = data["checks"]
    assert isinstance(checks, dict)
    assert checks["aup_coverage"]["passed"] is False
    assert [r["covered_share"] for r in checks["aup_coverage"]["rooms"]] == [0.0]


def test_collector_in_wet_room(candidate: dict[str, object]) -> None:
    """Коллектор — в санузле по экспликации (1-k/4), замечаний о запасном правиле нет."""
    apts = candidate["apartments"]
    assert isinstance(apts, list)
    for a in apts:
        k = a["number"][-1]
        assert a["heat"]["collector_room"] == f"1-{k}/4", a["number"]
    issues = candidate["issues"]
    assert isinstance(issues, list)
    assert "collector_fallback_entry" not in [i["code"] for i in issues]


def test_collector_falls_back_to_entry_without_wet_room(tmp_path: Path) -> None:
    """Без санузла в экспликации коллектор у входа с замечанием, топология чистая."""
    data = _variant(tmp_path, synth.build_floor(wet=False))
    raw_apts, raw_issues = data["apartments"], data["issues"]
    assert isinstance(raw_apts, list) and isinstance(raw_issues, list)
    assert all(a["heat"]["collector_room"] is None for a in raw_apts)
    codes = [i["code"] for i in raw_issues]
    assert codes.count("collector_fallback_entry") == 4
    assert not [c for c in codes if c.startswith("route_")]
    assert checks_topology_ok(data)


def test_heating_source_ov_shafts_keeps_stems_in_ov_shafts(
    inputs: dict[str, Path], tmp_path: Path
) -> None:
    """heating_source = ov_shafts: стояки в шахтах ОВ (как v4), справки про неиспользуемые нет."""
    raw = json.loads((ROOT / "params" / "v1.json").read_text(encoding="utf-8"))
    raw["heating_source"]["value"] = "ov_shafts"
    params = tmp_path / "params.json"
    params.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    proc = _run(inputs, tmp_path / "out", params=params)
    assert proc.returncode == 0, proc.stderr
    data = _candidate_of(tmp_path / "out")
    apts, issues = data["apartments"], data["issues"]
    assert isinstance(apts, list) and isinstance(issues, list)
    assert {a["heat"]["shaft"] for a in apts} == {"S00", "S02"}
    assert issues == []
    assert checks_topology_ok(data)


def test_registry_with_all_new_systems_end_to_end(tmp_path: Path) -> None:
    """Реестр со всеми системами этажа: DXF без ошибок, слои, превью, routes3d, кандидат."""
    labels = ("ДУ", "КДУ", "ОВ", "ВК", "ПД", "ВК")
    files = synth.write_inputs(synth.build_floor(shaft_labels=labels), tmp_path / "in")

    def row(system: str, mark: str, **extra: object) -> dict[str, object]:
        return {"system": system, "mark": mark, "role": "own", **extra}

    rows = [
        row("V1", "В1.1.1", dn_mm=50),
        row("T3", "Т3.1.1", dn_mm=50),
        row("DU", "ДУ-1", section_mm=[600, 400], floors=[2, 25], serves="corridor", ei="EI 150"),
        row("KDU", "КДУ-1", d_mm=400, valve="NZ"),
        row("DP", "ДП-1", section_mm=[500, 500], serves="lift", valve="NZ"),
        row("VZH", "ВЗ-1", d_mm=250, valve="NO", serves="apartments"),
        row("MO", "МО-1", section_mm=[300, 200]),
        row("VMOP", "ВМ-1", section_mm=[300, 200], valve="none"),
        row("PMOP", "ПМ-1", d_mm=200),
        row("TRV", "ТРВ-1", d_mm=300, shaft_id="S02", serves="parking"),
        row("K1", "К1-1", dn_mm=100),
        row("K2", "К2-1", dn_mm=100),
        row("K4", "К4-1", dn_mm=50),
        row("DRK", "ДРК-1", dn_mm=50, shaft_id="S03"),
    ]
    reg = tmp_path / "risers.json"
    reg.write_text(json.dumps({"schema": "cad_risers.v1", "risers": rows}), encoding="utf-8")
    proc = _run(files, tmp_path / "out", risers=reg)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "out" / "views" / FOLDER
    doc = readfile(str(out / "mep_routes.dxf"))
    assert not doc.audit().errors
    layers = {e.dxf.layer for e in doc.modelspace() if isinstance(e, Polyline)}
    assert {
        "M-OV-VZH",
        "M-OV-MO",
        "M-OV-VMOP",
        "M-OV-PMOP",
        "M-OV-TR",
        "M-PD-DU",
        "M-PD-KDU",
        "M-PD-DP",
        "M-VK-K1",
        "M-VK-K2",
        "M-VK-K4",
        "M-KV-DR",
    } <= layers
    data = json.loads((out / "candidate.json").read_text(encoding="utf-8"))
    assert data["risers_registry"]["risers"][2]["section_mm"] == [600, 400]
    assert data["risers_registry"]["risers"][2]["ei"] == "EI 150"
    assert {"M-OV-VZH", "M-PD-DU", "M-KV-DR"} <= set(data["routes"]["by_layer"])
    assert data["provenance"]["generator_version"] == "cad_mep.v16.13"
    preview = json.loads((out / "preview.json").read_text(encoding="utf-8"))
    assert {"M-NODE", "M-RISER"} <= set(preview["layers"])  # вертикали стояков в плане — точки
    assert {r["layer"] for r in _routes3d(out)["polylines"]} >= {"M-PD-DU", "M-KV-DR", "M-OV-TR"}
    # v14: ОЗК на подключении воздуховодов к шахте, клапаны ДУ/ДП на стояках, гильзы в перекрытии
    elements = _routes3d(out)["elements"]
    by_sub = {e["subtype"]: e for e in elements}
    assert {"fire_damper", "smoke_damper"} <= set(by_sub)
    assert by_sub["fire_damper"]["length_mm"] == 250
    slab = [e for e in elements if e["subtype"] == "slab"]
    assert {e["layer"] for e in slab} >= {"M-VK-V1", "M-VK-K1", "M-VK-K4"}
    assert all(e["axis"] == [0, 0, 1000] and e["dn_mm"] and e["outer_d_mm"] for e in slab)
