"""Стояки по реестру ИОС (cad_risers.v1) на синтетическом этаже: вода, пожаротушение, замечания."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from ezdxf.entities.circle import Circle
from ezdxf.entities.polyline import Polyline
from ezdxf.entities.text import Text
from ezdxf.filemanagement import readfile

from tests import synth
from tests.test_generator import FOLDER, _run, checks_topology_ok

JsonObj = dict[str, object]


def _dict(x: object) -> JsonObj:
    assert isinstance(x, dict)
    return x


def _strs(x: object) -> list[str]:
    """Стояки шахты без реестра — слои строками."""
    assert x is None or (isinstance(x, list) and all(isinstance(r, str) for r in x))
    return [str(r) for r in x] if isinstance(x, list) else []


def _list(x: object) -> list[JsonObj]:
    assert isinstance(x, list)
    return [_dict(i) for i in x]


def _row(
    system: str,
    mark: str,
    role: str = "own",
    count: int = 1,
    shaft_id: str | None = None,
    dn_mm: int | None = 50,
) -> JsonObj:
    return {
        "system": system,
        "mark": mark,
        "dn_mm": dn_mm,
        "role": role,
        "count": count,
        "shaft_id": shaft_id,
        "source": "ИОС (тест)",
        "note": None,
    }


FULL = [
    _row("V1", "В1.1.1"),
    _row("T3", "Т3.1.1"),
    _row("T4", "Т4.1.1", dn_mm=40),
    _row("V1", "В1.2.1", "transit"),
    _row("T3", "Т3.2.1", "transit"),
    _row("T4", "Т4.2.1", "transit", dn_mm=40),
    _row("VPV", "В2.1", count=2, dn_mm=65),
    _row("AUP", "В21.1", dn_mm=100),
    _row("FS", "В2.6", count=2, dn_mm=80),
]


class Built:
    def __init__(self, out: Path, reg_path: Path | None) -> None:
        self.dir = out / "views" / FOLDER
        self.reg_path = reg_path
        self.data: JsonObj = json.loads((self.dir / "candidate.json").read_text(encoding="utf-8"))

    def issues(self, code: str) -> list[str]:
        return [str(i["message"]) for i in _list(self.data["issues"]) if i["code"] == code]

    def shafts(self) -> dict[str, JsonObj]:
        return {str(s["id"]): s for s in _list(self.data["shafts"])}

    def apts(self) -> list[JsonObj]:
        return _list(self.data["apartments"])

    def water_shafts(self) -> set[object]:
        return {_dict(a["water"])["shaft"] for a in self.apts()}

    def marks(self, shaft: str) -> list[str]:
        risers = self.shafts()[shaft]["risers"]
        return [str(r["mark"]) for r in _list(risers or []) if r["mark"]]

    def by_layer(self, layer: str) -> dict[str, float]:
        by_layer = _dict(_dict(self.data["routes"])["by_layer"])
        row = _dict(by_layer.get(layer, {"plan_m": 0.0, "polylines": 0}))
        return {k: float(str(v)) for k, v in row.items()}

    def pk_ids(self) -> list[str]:
        return [i for i, s in self.shafts().items() if s["systems"] == ["ПК"]]

    def vk_mop_ids(self) -> list[str]:
        return [
            i for i, s in self.shafts().items() if s["systems"] == ["ВК"] and s["place"] == "mop"
        ]


def _build(
    tmp_path: Path,
    rows: list[JsonObj] | None,
    floor: synth.Floor | None = None,
    params: Path | None = None,
) -> Built:
    files = synth.write_inputs(floor or synth.build_floor(), tmp_path / "in")
    reg: Path | None = None
    if rows is not None:
        reg = tmp_path / "risers.json"
        reg.write_text(
            json.dumps({"schema": "cad_risers.v1", "risers": rows}, ensure_ascii=False),
            encoding="utf-8",
        )
    proc = _run(files, tmp_path / "out", risers=reg, params=params)
    assert proc.returncode == 0, proc.stderr
    return Built(tmp_path / "out", reg)


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return _build(tmp_path_factory.mktemp("full"), FULL)


@pytest.fixture(scope="module")
def two_vk(tmp_path_factory: pytest.TempPathFactory) -> Built:
    floor = synth.build_floor(shaft_labels=("ОВ", "ПК", "ВК", "ВК", "ПК", "ВК"))
    return _build(tmp_path_factory.mktemp("two_vk"), FULL, floor)


def test_provenance_and_registry_in_candidate(full: Built) -> None:
    prov = _dict(full.data["provenance"])
    assert full.reg_path is not None
    assert prov["generator_version"] == "cad_mep.v16.13"
    assert prov["risers_sha256"] == hashlib.sha256(full.reg_path.read_bytes()).hexdigest()
    assert full.data["risers_registry"] == {"schema": "cad_risers.v1", "risers": FULL}
    assert full.issues("risers_registry_missing") == []


def test_water_risers_in_one_shaft_with_marks(full: Built) -> None:
    (vk,) = full.vk_mop_ids()
    assert full.marks(vk) == ["В1.1.1", "Т3.1.1", "Т4.1.1", "В1.2.1", "Т3.2.1", "Т4.2.1"]
    water = [r for r in _list(full.shafts()[vk]["risers"]) if r["mark"]]
    assert [r["role"] for r in water] == ["own"] * 3 + ["transit"] * 3
    assert [r["dn_mm"] for r in water] == [50, 50, 40, 50, 50, 40]
    assert full.water_shafts() == {vk}


def test_transit_has_no_horizontal(tmp_path: Path) -> None:
    """Транзитный В1 — только вертикаль: длина слоя по плану та же, что без него."""
    base = _build(tmp_path / "a", [_row("V1", "В1.1.1"), _row("T3", "Т3.1.1")])
    only_transit = _build(tmp_path / "b", [_row("V1", "В1.2.1", "transit"), _row("T3", "Т3.1.1")])
    assert base.by_layer("M-VK-V1")["plan_m"] > 0
    assert only_transit.by_layer("M-VK-V1") == {"plan_m": 0.0, "len3d_m": 3.3, "polylines": 1}
    assert only_transit.by_layer("M-VK-T3") == base.by_layer("M-VK-T3")


def test_t4_runs_along_corridor_without_dangling_ends(full: Built) -> None:
    t4 = full.by_layer("M-VK-T4")
    assert 0 < t4["plan_m"] < full.by_layer("M-VK-T3")["plan_m"]  # без вводов в квартиры
    last = [a for a in full.apts() if _dict(a["water"])["t4_last_of_branch"]]
    assert len(last) == 2  # по одной на сторону от шахты
    assert checks_topology_ok(full.data)
    topo = _dict(full.data["topology"])
    assert _dict(_dict(topo["layers"])["M-VK-T4"])["dangling"] == 0
    assert _dict(topo["totals"])["same_layer_crossings"] == 0


def test_fire_risers_in_pk_niches(full: Built) -> None:
    pk1, pk2 = sorted(full.pk_ids())
    assert sorted(full.marks(pk1) + full.marks(pk2)) == sorted(
        ["В2.1", "В2.1", "В21.1", "В2.6", "В2.6"]
    )
    for pk in (pk1, pk2):
        assert "В2.1" in full.marks(pk)  # каждый из двух стояков ВПВ — в своей нише
    # горизонталей ВПВ нет: на слое только вертикали стояков (ВПВ и пожарные)
    assert full.by_layer("M-PT-VPV")["plan_m"] == 0.0
    assert full.by_layer("M-PT-VPV")["polylines"] == 4
    assert full.by_layer("M-PT-AUP")["plan_m"] > 0  # магистраль АУП — от стояка АУП
    assert _dict(_dict(full.data["checks"])["aup_coverage"])["passed"]
    fire = _dict(_dict(full.data["routes"])["fire"])
    assert fire["vpv_paths_m"] == [] and fire["source_shaft"] in {pk1, pk2}


def test_auto_and_shared_shaft_notes(full: Built) -> None:
    pk1, pk2 = sorted(full.pk_ids())
    auto = full.issues("riser_auto_shaft")
    assert len(auto) == 2 and all("поставлен в" in m and "автоматически" in m for m in auto)
    assert all("В2.1" in m for m in auto)
    assert {m.split(" поставлен в ")[1].split(" ")[0] for m in auto} == {pk1, pk2}
    shared = full.issues("riser_shaft_shared")  # ниш две: АУП и пожарные стояки — общие
    assert (
        len(shared) == 2 and any("В21.1" in m for m in shared) and any("В2.6" in m for m in shared)
    )
    assert full.issues("riser_shaft_missing") == []


def test_dxf_riser_labels(full: Built) -> None:
    doc = readfile(str(full.dir / "mep_routes.dxf"))
    texts = {e.dxf.text for e in doc.modelspace() if isinstance(e, Text)}
    assert {"В1.1.1 Ø50", "Т4.2.1 Ø40 транзит", "В21.1 Ø100", "В2.6 Ø80"} <= texts
    assert not doc.audit().errors


def test_unused_vk_shaft_is_noted(two_vk: Built) -> None:
    ids = two_vk.vk_mop_ids()
    assert len(ids) == 2
    used = [i for i in ids if two_vk.marks(i)]
    unused = [i for i in ids if not two_vk.marks(i)]
    assert len(used) == 1 and len(unused) == 1
    notes = two_vk.issues("riser_shaft_unused")
    assert len(notes) == 1 and unused[0] in notes[0] and used[0] in notes[0]
    assert two_vk.water_shafts() == set(used)
    assert checks_topology_ok(two_vk.data)


def test_without_registry_stems_follow_shaft_labels(tmp_path: Path) -> None:
    """Без реестра — как v5: стояки по подписям шахт, ВПВ от шахты ВК, справка про реестр."""
    floor = synth.build_floor(shaft_labels=("ОВ", "ПК", "ВК", "ВК", "ПК", "ВК"))
    built = _build(tmp_path, None, floor)
    assert _dict(built.data["provenance"])["risers_sha256"] is None
    assert built.data["risers_registry"] is None
    assert len(built.issues("risers_registry_missing")) == 1
    assert "справка: реестр стояков не задан" in built.issues("risers_registry_missing")[0]
    shafts = built.shafts()
    for s in shafts.values():
        _strs(s["risers"])
    # ВПВ и АУП — на шахте ВК у ПК, а не в нише ПК
    vpv = [sid for sid, s in shafts.items() if "M-PT-VPV" in _strs(s["risers"])]
    assert vpv and all(shafts[sid]["systems"] == ["ВК"] for sid in vpv)
    assert built.issues("riser_shaft_unused") == []


def test_explicit_shaft_id(tmp_path: Path) -> None:
    pk = _build(tmp_path / "probe", FULL).pk_ids()
    last = sorted(pk)[-1]
    rows = [
        _row("V1", "В1.1.1"),
        _row("T3", "Т3.1.1"),
        _row("VPV", "В2.1", shaft_id=last),
        _row("AUP", "В21.1", shaft_id="S99"),  # такой шахты нет — замечание и автоматика
    ]
    built = _build(tmp_path / "run", rows)
    assert "В2.1" in built.marks(last)
    assert built.issues("riser_shaft_invalid") and "S99" in built.issues("riser_shaft_invalid")[0]
    assert len(built.issues("riser_auto_shaft")) == 1  # только АУП; ВПВ задана явно
    assert built.issues("riser_system_absent") == [
        "справка: в реестре стояков нет системы Т4 — её трассы не строятся"
    ]


def test_missing_shafts_are_reported(tmp_path: Path) -> None:
    """Нет ниш ПК и шахты ВК в МОП: стояк не рисуется, замечание riser_shaft_missing."""
    floor = synth.build_floor(shaft_labels=("ОВ", "ОВ", "ОВ", "ОВ", "ОВ", "ВК"))
    built = _build(tmp_path, FULL, floor)
    missing = built.issues("riser_shaft_missing")
    assert len(missing) == len(FULL)
    assert all(not m.startswith("справка") for m in missing)
    # стояки К1 с автоматической маркой «Ст К1-…» (шахта ВК в квартире) — не из реестра
    for sid in built.shafts():
        assert not [m for m in built.marks(sid) if not m.startswith("Ст К1-")]
    assert built.by_layer("M-VK-V1")["polylines"] == 0
    assert built.by_layer("M-PT-VPV")["polylines"] == 0


# ---------- остальные системы реестра: вентиляция, дымоудаление, подпор, канализация (cad_mep.v11)
BASE = [_row("V1", "В1.1.1"), _row("T3", "Т3.1.1")]
FLOOR_MM = 47600  # отметка этажа в синтетическом листе


def _air(system: str, mark: str, **extra: object) -> JsonObj:
    return {**_row(system, mark, dn_mm=None), **extra}


def _valves(built: Built) -> list[float]:
    """Высоты отметок клапанов над чистым полом: круги M-NODE на высотах клапанов.

    НО-клапан стоит на оси воздуховода (2850), где есть и решётки: он — круг у стояка M-RISER.
    """
    doc = readfile(str(built.dir / "mep_routes.dxf"))
    circles = [e for e in doc.modelspace() if isinstance(e, Circle)]
    risers = [
        (float(e.dxf.center[0]), float(e.dxf.center[1]))
        for e in circles
        if e.dxf.layer == "M-RISER"
    ]
    out: list[float] = []
    for e in circles:
        if e.dxf.layer != "M-NODE":
            continue
        z = round(float(e.dxf.center[2]) - FLOOR_MM)
        at_riser = any(
            abs(float(e.dxf.center[0]) - x) < 1 and abs(float(e.dxf.center[1]) - y) < 1
            for x, y in risers
        )
        if z in (700, 2500, 2700) or (z == 2850 and at_riser):
            out.append(z)
    return sorted(out)


def _shaft_of(built: Built, mark: str) -> list[str]:
    return [
        sid
        for sid, s in built.shafts().items()
        if mark in [str(r["mark"]) for r in _list(s["risers"] or [])]
    ]


def _floor_with(*labels: str) -> synth.Floor:
    return synth.build_floor(shaft_labels=labels)


def test_du_in_du_shaft_with_nz_valve(tmp_path: Path) -> None:
    floor = _floor_with("ДУ", "ПК", "ОВ", "ВК", "ПК", "ВК")
    built = _build(tmp_path, [*BASE, _air("DU", "ДУ-1")], floor)
    (sid,) = _shaft_of(built, "ДУ-1")
    assert built.shafts()[sid]["systems"] == ["ДУ"]
    # valve не задан — нормально закрытый; v12: плюс узел патрубка клапана на той же отметке
    assert _valves(built) == [2700, 2700]
    assert built.by_layer("M-PD-DU")["polylines"] == 2  # стояк и патрубок клапана в стене шахты
    assert built.by_layer("M-PD-DU")["plan_m"] > 0.0
    assert built.issues("riser_shaft_missing") == []
    assert checks_topology_ok(built.data)


def test_valve_heights_per_system(tmp_path: Path) -> None:
    floor = _floor_with("ДУ", "КДУ", "ОВ", "ВК", "ПК", "ВК")
    rows = [
        *BASE,
        _air("DU", "ДУ-1", valve="NZ"),
        _air("KDU", "КДУ-1"),
        _air("DP", "ДП-1"),  # ПД нет — ОВ
        _air("VZH", "ВЗ-1", valve="NO"),
        _air("MO", "МО-1", valve="none"),  # без клапана
        _air("VMOP", "ВМ-1"),  # valve не задан — НО-клапана нет
        _air("PMOP", "ПМ-1", valve="NO"),  # НО-отметка только у VZH, MO, VMOP
    ]
    built = _build(tmp_path, rows, floor)
    assert _valves(built) == [700, 2500, 2700, 2700, 2850]  # v12: ДУ — ещё и узел патрубка


def test_dp_goes_to_pd_shaft_else_to_ov(tmp_path: Path) -> None:
    rows = [*BASE, _air("DP", "ДП-1")]
    with_pd = _build(tmp_path / "pd", rows, _floor_with("ПД", "ПК", "ОВ", "ВК", "ПК", "ВК"))
    (sid,) = _shaft_of(with_pd, "ДП-1")
    assert with_pd.shafts()[sid]["systems"] == ["ПД"]
    no_pd = _build(tmp_path / "ov", rows)
    (sid,) = _shaft_of(no_pd, "ДП-1")
    assert no_pd.shafts()[sid]["systems"] == ["ОВ"]
    assert _valves(no_pd) == [2500]


def test_missing_shaft_is_reported_not_invented(tmp_path: Path) -> None:
    systems = ("DU", "KDU", "DRK", "TRV")
    rows = [*BASE, *(_air(s, f"{s}-1") for s in systems)]
    built = _build(tmp_path, rows)  # подписей ДУ и КДУ на плане нет; ДРК и ТРВ — только по shaft_id
    missing = built.issues("riser_shaft_missing")
    assert len(missing) == 4
    assert all(f"{s}-1 ({s})" in m for s, m in zip(systems, missing, strict=True))
    for layer in ("M-PD-DU", "M-PD-KDU", "M-KV-DR", "M-OV-TR"):
        assert built.by_layer(layer)["polylines"] == 0
    assert _valves(built) == []


def test_count_takes_next_free_shafts(tmp_path: Path) -> None:
    built = _build(tmp_path / "a", [*BASE, _air("VZH", "ВЗ-1", count=2, valve="NO")])
    ov = sorted(i for i, s in built.shafts().items() if s["systems"] == ["ОВ"])
    assert len(ov) == 2 and sorted(_shaft_of(built, "ВЗ-1")) == ov
    assert _valves(built) == [2850, 2850]
    over = _build(tmp_path / "b", [*BASE, _air("VZH", "ВЗ-1", count=3)])
    assert len(_shaft_of(over, "ВЗ-1")) == 2
    (note,) = over.issues("riser_shaft_missing")
    assert "ВЗ-1" in note and "2 из 3" in note
    # стояки одной марки не делят шахту (замечание про нехватку шахт уже проверено выше)
    assert len(set(_shaft_of(over, "ВЗ-1"))) == 2


def test_explicit_shaft_class_mismatch_and_invalid(tmp_path: Path) -> None:
    probe = _build(tmp_path / "probe", BASE)
    ov = sorted(i for i, s in probe.shafts().items() if s["systems"] == ["ОВ"])
    rows = [
        *BASE,
        _air("DU", "ДУ-1", shaft_id=ov[0]),  # чужой класс: ставится, справка
        _air("DU", "ДУ-2", shaft_id="S99"),  # такой шахты нет: замечание, автовыбор (ДУ нет)
        _air("DRK", "ДРК-1", shaft_id=ov[1]),  # у дренажа класса нет: справки нет
    ]
    built = _build(tmp_path / "run", rows)
    assert _shaft_of(built, "ДУ-1") == [ov[0]] and _shaft_of(built, "ДРК-1") == [ov[1]]
    (mismatch,) = built.issues("riser_shaft_class_mismatch")
    assert "ДУ-1" in mismatch and ov[0] in mismatch
    (invalid,) = built.issues("riser_shaft_invalid")
    assert "ДУ-2" in invalid and "S99" in invalid
    assert [m for m in built.issues("riser_shaft_missing") if "ДУ-2" in m]


def test_transit_has_riser_without_valve(tmp_path: Path) -> None:
    floor = _floor_with("ДУ", "ПК", "ОВ", "ВК", "ПК", "ВК")
    built = _build(tmp_path, [*BASE, _air("DU", "ДУ-1", role="transit")], floor)
    assert len(_shaft_of(built, "ДУ-1")) == 1
    assert _valves(built) == []


def test_registry_k1_replaces_automatic_sewer(tmp_path: Path) -> None:
    def k1_layer(built: Built) -> list[str]:
        """Шахты, где есть вертикаль слоя К1."""
        return [
            sid
            for sid, s in built.shafts().items()
            if any(r["layer"] == "M-VK-K1" for r in _list(s["risers"] or []))
        ]

    auto = _build(tmp_path / "auto", BASE)  # К1 нет в реестре: по подписи ВК в квартире, как v9
    (apt_shaft,) = k1_layer(auto)
    assert auto.shafts()[apt_shaft]["place"] == "apartment"
    reg = _build(tmp_path / "reg", [*BASE, _air("K1", "К1-1")])
    (mop_shaft,) = k1_layer(reg)
    assert reg.shafts()[mop_shaft]["place"] == "mop"
    assert reg.shafts()[mop_shaft]["systems"] == ["ВК"]
    assert _shaft_of(reg, "К1-1") == [mop_shaft]
    assert reg.by_layer("M-VK-K1")["polylines"] == 1


# ---------- автовыбор шахты: наименее загруженная, K2/K4 в обход воды (cad_mep.v11)
def _ov_ids(built: Built) -> list[str]:
    return sorted(i for i, s in built.shafts().items() if s["systems"] == ["ОВ"])


def test_marks_of_same_class_go_to_different_shafts(tmp_path: Path) -> None:
    built = _build(tmp_path, [*BASE, _air("VZH", "ВЗ-1"), _air("VZH", "ВЗ-2")])
    ov = _ov_ids(built)
    assert len(ov) == 2
    assert _shaft_of(built, "ВЗ-1") == [ov[0]] and _shaft_of(built, "ВЗ-2") == [ov[1]]
    assert built.issues("riser_shaft_missing") == []


def test_third_mark_goes_to_least_loaded_shaft(tmp_path: Path) -> None:
    rows = [*BASE, *(_air("VZH", f"ВЗ-{n}") for n in (1, 2, 3)), _air("MO", "МО-1")]
    built = _build(tmp_path, rows)
    ov = _ov_ids(built)
    assert [_shaft_of(built, f"ВЗ-{n}") for n in (1, 2, 3)] == [[ov[0]], [ov[1]], [ov[0]]]
    assert _shaft_of(built, "МО-1") == [ov[1]]  # после ВЗ-3 в первой три места, во второй два
    assert built.issues("riser_shaft_missing") == []


def test_sewer_avoids_water_shaft(tmp_path: Path) -> None:
    floor = _floor_with("ОВ", "ПК", "ВК", "ВК", "ПК", "ВК")
    rows = [*BASE, _air("K2", "К2-1"), _air("K4", "К4-1")]
    built = _build(tmp_path, rows, floor)
    vk = built.vk_mop_ids()
    assert len(vk) == 2
    (water,) = {sid for sid in vk if built.marks(sid) and "В1.1.1" in built.marks(sid)}
    (dry,) = set(vk) - {water}
    assert _shaft_of(built, "К2-1") == [dry] and _shaft_of(built, "К4-1") == [dry]
    assert built.issues("riser_shaft_missing") == []


def test_sewer_goes_to_water_shaft_when_no_other(tmp_path: Path) -> None:
    """Вода ставится в одну шахту; если ВК-шахта одна, К2 и К4 идут к воде без замечаний."""
    built = _build(tmp_path, [*BASE, _air("K2", "К2-1"), _air("K4", "К4-1")])  # ВК в МОП одна
    (vk,) = built.vk_mop_ids()
    assert {"В1.1.1", "К2-1", "К4-1"} <= set(built.marks(vk))
    assert built.issues("riser_shaft_missing") == []


def test_explicit_shaft_takes_all_risers_of_record(tmp_path: Path) -> None:
    ov = _ov_ids(_build(tmp_path / "probe", BASE))
    built = _build(tmp_path / "run", [*BASE, _air("VZH", "ВЗ-1", count=2, shaft_id=ov[1])])
    assert _shaft_of(built, "ВЗ-1") == [ov[1]]
    assert built.marks(ov[1]).count("ВЗ-1") == 2
    assert built.issues("riser_shaft_missing") == []


def _relabel_section(floor: synth.Floor, old: str, new: str) -> None:
    """Марки квартиры old («1-3/») переводит в другую секцию: подписи плана и экспликацию."""
    floor.labels = [(t.replace(old, new), x, y) for t, x, y in floor.labels]
    floor.expl = [(t.replace(old, new), n, a) for t, n, a in floor.expl]


def _water_polylines(built: Built, layer: str) -> list[tuple[tuple[int, int, int], ...]]:
    doc = readfile(str(built.dir / "mep_routes.dxf"))
    return [
        tuple((round(x), round(y), round(z)) for x, y, z in e.points())
        for e in doc.modelspace()
        if isinstance(e, Polyline) and e.dxf.layer == layer
    ]


def test_two_sections_on_one_shaft_have_no_duplicate_trunks(tmp_path: Path) -> None:
    """Одна шахта ВК питает две секции: магистраль и ввод воды строятся один раз, без дублей."""
    floor = synth.build_floor(shaft_labels=("ОВ", "ПК", "ВК", "ВК", "ПК", "ВК"))
    _relabel_section(floor, "1-3/", "2-1/")
    _relabel_section(floor, "1-4/", "2-2/")
    probe = _build(tmp_path / "probe", FULL, floor)
    shaft = sorted(probe.vk_mop_ids())[0]
    rows = [_row("V1", "В1.1.1", shaft_id=shaft), _row("T3", "Т3.1.1", shaft_id=shaft)]
    built = _build(tmp_path / "run", rows, floor)
    assert len(built.apts()) == 4
    assert built.water_shafts() == {shaft}
    for layer in ("M-VK-V1", "M-VK-T3"):
        lines = _water_polylines(built, layer)
        assert lines, layer
        assert len(lines) == len(set(lines)), f"{layer}: дублирующиеся отрезки"
        leadins = [p for p in lines if len(p) == 2]
        assert len(leadins) == len(set(leadins))
