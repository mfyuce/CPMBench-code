"""K1/K2 gercekcilik katmanlari: uretim kurallari, alici haritasi, algi hatalari (sentetik senaryo; CARLA gerekmez)."""
import json, math, sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest
from annotations import ann_path, iter_public, read_scenario
from inject_offline import inject_scenario
from realism_layers import (GenerationRules, FAULT_LEVELS, _faults_job, apply_faults, ldm_view, main, thin)
from world_frame import en_to_latlon, object_world_xy, world_to_ego_xy

N_ST, TICKS = 6, 200


def clean_scenario(sid="s00001"):
    """6 arac + 3 arka plan araci, farkli hizlarda; her istasyon 80 m icindeki herkesi gorur."""
    act = {i: (10.0 * i, 4.0 * i, 2.0 * i, 0.5 * i) for i in range(1, 10)}          # X0, Y0, vX, vY
    recs = []
    for ts in range(TICKS):
        pos = {i: (x + vx * ts * .1, y + vy * ts * .1, vx, vy) for i, (x, y, vx, vy) in act.items()}
        for st in range(1, N_ST + 1):
            X, Y, vx, vy = pos[st]
            lat, lon = en_to_latlon(X, Y)
            yaw = math.atan2(vy, vx)
            h = (90.0 - math.degrees(yaw)) % 360
            c, s = math.cos(yaw), math.sin(yaw)
            objs = []
            for i, (ox, oy, ovx, ovy) in pos.items():
                x, y = world_to_ego_xy(lat, lon, h, ox, oy)
                if i != st and math.hypot(x, y) <= 80:
                    objs.append({"objectID": 1000 * st + i, "xDistance": round(x, 2), "yDistance": round(y, 2), "zDistance": 0.0,
                                 "xSpeed": round(ovx * c + ovy * s, 2), "ySpeed": round(-ovx * s + ovy * c, 2),
                                 "objectClassification": "vehicle", "detectionConfidence": 0.9, "groundTruthID": i,
                                 "isMalicious": False, "attackType": None})
            g = ts * 100 % 65536
            recs.append({"protocolVersion": 2, "messageID": 14, "stationID": st, "generationDeltaTime": g,
                         "managementContainer": {"stationID": st, "generationDeltaTime": g,
                                                 "referencePosition": {"latitude": lat, "longitude": lon, "altitude": 0.0}},
                         "stationDataContainer": {"vehicleData": {"speed": math.hypot(vx, vy), "heading": h, "acceleration": 0.0,
                                                                  "length": 4.5, "width": 1.8, "height": 1.5}},
                         "sensors": [], "perceivedObjects": objs, "numberOfPerceivedObjects": len(objs),
                         "scenarioID": sid, "timestep": ts, "label": "benign"})
    return recs


def dump(d, recs, sid="s00001"):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return d / f"{sid}.jsonl"


def build(tmp, attack, clean=None):
    f = dump(tmp / "clean", clean or clean_scenario())
    inject_scenario(f, tmp / "v3", attack, 0.5 if attack != "benign_only" else 0.0, seed=7, no_truth=True)
    p = tmp / "v3" / f.name
    recs, ids = read_scenario(p), [a["trueStationID"] for a in iter_public(ann_path(p))]
    wire, wid = thin(recs, ids, list(iter_public(f)))
    return recs, ids, wire, wid


def test_rules_thresholds():
    g = GenerationRules()
    assert g.step(0, {1: (0, 0, 1, 0)}) == {1}                      # yeni nesne
    assert g.step(1, {1: (3.9, 0, 1, 0)}) is None                   # 4 m altinda
    assert g.step(2, {1: (4.1, 0, 1, 0)}) == {1}
    assert g.step(3, {1: (4.1, 0, 1.6, 0)}) == {1}                  # > 0.5 m/s
    assert g.step(4, {1: (4.1, 0, 1.6, 0), 2: (9, 9, 0, 0)}) == {2}  # yalniz yeni nesne konur
    assert g.step(13, {1: (4.1, 0, 1.6, 0)}) == {1}                 # son dahil edilisten 1 s sonra
    g = GenerationRules()
    assert [t for t in range(31) if g.step(t, {}) is not None] == [0, 10, 20, 30]   # nesnesiz 1 s


ATTACKS = ["benign_only", "ghost_vehicle", "position_falsification", "object_pos_falsification", "replay", "sybil", "coordinated_fdi", "object_removal"]


@pytest.mark.parametrize("attack", ATTACKS)
def test_wire_is_subset_and_gap_bounded(tmp_path, attack):
    recs, ids, wire, wid = build(tmp_path, attack)
    assert 0 < len(wire) < len(recs)
    full = {(r["timestep"], r["stationID"]): r for r in recs}
    by = defaultdict(list)
    for r in wire:
        src = {o["objectID"]: o for o in full[(r["timestep"], r["stationID"])]["perceivedObjects"]}
        assert all(src[o["objectID"]] == o for o in r["perceivedObjects"])     # icerik degismez, yalniz secilir
        assert r["numberOfPerceivedObjects"] == len(r["perceivedObjects"])
        by[r["stationID"]].append(r["timestep"])
    for v in by.values():
        assert max(b - a for a, b in zip(v, v[1:])) <= 10
    if attack != "benign_only":
        assert any(r["label"] != "benign" for r in wire)


@pytest.mark.parametrize("attack", ["position_falsification", "object_pos_falsification", "sybil"])
def test_message_rate_does_not_reveal_redrawn_offsets(tmp_path, attack):
    """Ayni istasyonlar saldiri olsa da olmasa da ayni tiklerde gonderir."""
    _, _, w0, _ = build(tmp_path / "a", "benign_only")
    _, _, w1, i1 = build(tmp_path / "b", attack)
    own = {(r["timestep"], r["stationID"]) for r, t in zip(w1, i1) if r["stationID"] == t}
    assert own == {(r["timestep"], r["stationID"]) for r in w0}


def test_ldm_dense_unique_and_accurate(tmp_path):
    _, _, wire, wid = build(tmp_path, "benign_only")
    ldm, lid = ldm_view(wire, wid)
    keys = [(r["timestep"], r["stationID"]) for r in ldm]
    assert len(set(keys)) == len(keys) == len(lid)
    assert {k[1] for k in keys} == set(range(1, N_ST + 1))
    assert max(r["ldmAge"] for r in ldm) == 9
    clean = {(r["timestep"], r["stationID"]): r for r in clean_scenario()}
    for r in ldm[::37]:
        c = clean.get((r["timestep"], r["stationID"]))
        if c is None:
            continue                                                  # son mesajdan sonraki tasinmis kuyruk
        true = {o["objectID"]: object_world_xy(c, o) for o in c["perceivedObjects"]}
        for o in r["perceivedObjects"]:
            if o["objectID"] in true:
                a, b = object_world_xy(r, o), true[o["objectID"]]
                assert math.hypot(a[0] - b[0], a[1] - b[1]) < 0.1     # sabit hizda tasima hatasiz


def test_ldm_windows_and_labels_come_from_sent_messages(tmp_path):
    _, _, wire, wid = build(tmp_path, "replay")
    ldm, _ = ldm_view(wire, wid)
    win = lambda rs: {(r["stationID"], (r["timestep"] + 9) // 10) for r in rs}
    att = lambda rs: win([r for r in rs if r["label"] != "benign"])
    assert win(ldm) == win(wire) and att(ldm) == att(wire)
    assert all(r["label"] == "benign" for r in ldm if r["ldmAge"] > 0)


def test_replay_resends_what_was_sent(tmp_path):
    _, _, wire, _ = build(tmp_path, "replay")
    clean = {(r["timestep"], r["stationID"]): r for r in clean_scenario()}
    rep = [r for r in wire if r["label"] == "replay"]
    assert rep
    for r in rep:
        old = clean[(r["timestep"] - 10, r["stationID"])]
        assert r["managementContainer"]["referencePosition"] == old["managementContainer"]["referencePosition"]


@pytest.mark.parametrize("level", sorted(FAULT_LEVELS))
def test_faults_logged_deterministic_and_rates(level):
    clean = clean_scenario()
    a, la = apply_faults(clean, level, "x")
    b, lb = apply_faults(clean, level, "x")
    assert a == b and la == lb and clean == clean_scenario()          # tekrarlanabilir, girdi degismez
    log = {(e["timestep"], e["stationID"]): e for e in la}
    none = {"missed": [], "false_positive": [], "id_switch": []}
    for c, n in zip(clean, a):
        e = log.get((c["timestep"], c["stationID"]), none)
        assert len(n["perceivedObjects"]) == len(c["perceivedObjects"]) - len(e["missed"]) + len(e["false_positive"])
        ids = [o["objectID"] for o in n["perceivedObjects"]]
        assert len(set(ids)) == len(ids) and all(0 <= i <= 65535 for i in ids)
        assert {o["objectID"] for o in n["perceivedObjects"] if o["groundTruthID"] is None} == set(e["false_positive"])
        assert not any(o["isMalicious"] for o in n["perceivedObjects"])
    P = FAULT_LEVELS[level]
    miss = sum(len(e["missed"]) for e in la) / sum(len(c["perceivedObjects"]) for c in clean)
    want = P["p_start"] * P["miss_len"] / (1 + P["p_start"] * P["miss_len"])
    assert abs(miss - want) < 0.35 * want


def test_faults_then_inject_then_cps_cli_and_features(tmp_path):
    for i in (1, 2):
        dump(tmp_path / "clean", clean_scenario(f"s0000{i}"), f"s0000{i}")
    main(["faults", "--clean-dir", str(tmp_path / "clean"), "--out-dir", str(tmp_path / "clean_f1"), "--level", "1", "--workers", "1"])
    for i in (1, 2):
        inject_scenario(tmp_path / "clean_f1" / f"s0000{i}.jsonl", tmp_path / "v3_f1", "ghost_vehicle", 0.5, seed=i, no_truth=True)
    main(["cps", "--data-dir", str(tmp_path / "v3_f1"), "--clean-dir", str(tmp_path / "clean_f1"),
          "--out-dir", str(tmp_path / "v3_f1_cps"), "--workers", "1"])
    pub = next(iter_public(tmp_path / "v3_f1_cps" / "wire" / "s00001.jsonl"))
    assert "label" not in pub and all("groundTruthID" not in o for o in pub["perceivedObjects"])
    from feature_extractor import load_dataset, set_feature_set, FEATURE_COLS
    from gnn_models import build_scenario_graph_sequence
    from eval_unit import make_units
    set_feature_set("plaus")
    try:
        df = load_dataset(tmp_path / "v3_f1_cps" / "ldm", verbose=False)
        u, cols = make_units(df, FEATURE_COLS)
        assert u["label_bin"].nunique() == 2 and not u[cols].isna().any().any()
        s = build_scenario_graph_sequence(tmp_path / "v3_f1_cps" / "ldm" / "s00001.jsonl", FEATURE_COLS, edge_mode="proximity")
        n = sum(int(x.mask_w.sum()) for x in s["snapshots"])
        assert n == (u["scenario_id"] == "s00001").sum()              # GNN ve tablosal ayni birimler
    finally:
        set_feature_set("base")


def test_k4_stats_and_delay():
    import numpy as np, pandas as pd
    from k4_attack_stats import analyse
    rng = np.random.default_rng(0)
    rows = []
    for sid, att in (("a", 1), ("b", 1), ("c", 0)):
        for st in (1, 2):
            for w in range(1, 21):
                y = int(att and st == 1 and w > 5)
                p = int(y and w > 7)                                  # 3. saldiri penceresinde yakalanir
                rows.append((sid, st, w, y, p, 0.9 * p + 0.05 * rng.random()))
    d = pd.DataFrame(rows, columns=["scenario_id", "station_id", "window", "y_true", "y_pred", "p_attack"])
    man = pd.DataFrame({"scenario_id": ["a", "b", "c"], "attack_type": ["replay", "replay", "benign_only"]})
    t = analyse({"s1": {"M": d}, "s2": {"M": d}}, man, B=20).set_index("attack")
    assert t.loc["replay", "delay_median_s"] == 3 and t.loc["replay", "missed_stations"] == 0
    assert abs(t.loc["replay", "F1"] - 26 / 28) < 1e-9 and t.loc["benign_only", "FPR"] == 0
    assert t.loc["replay", "F1_lo"] <= t.loc["replay", "F1"] <= t.loc["replay", "F1_hi"]


def test_t7_public_record_has_no_trace_and_annotation_lists_removed(tmp_path):
    """K9: silinen nesne yayimlanan dosyada hicbir iz birakmaz; annotation'da kimligi yazar."""
    recs, ids, wire, wid = build(tmp_path, "object_removal")
    clean = {(r["timestep"], r["stationID"]): r for r in clean_scenario()}
    p = tmp_path / "v3" / "s00001.jsonl"
    assert "removed" not in p.read_text()
    anns = list(iter_public(ann_path(p)))
    hit = [a for a in anns if a["label"] == "object_removal"]
    assert hit and all(("removedObjects" in a) == (a["label"] == "object_removal") for a in anns)
    for r, a in zip(recs, anns):
        c = clean[(r["timestep"], r["stationID"])]
        gone = {o["objectID"] for o in a.get("removedObjects", [])}
        assert [o["objectID"] for o in c["perceivedObjects"] if o["objectID"] not in gone] == [o["objectID"] for o in r["perceivedObjects"]]


def test_t7_generation_rules_hide_trigger_and_label_only_due_objects(tmp_path):
    recs, ids, wire, wid = build(tmp_path, "object_removal")
    hidden = {(r["timestep"], r["stationID"]): {o["objectID"] for o in r.get("removedObjects", [])} for r in recs}
    att = {k[1] for k, v in hidden.items() if v}
    n = 0
    for r in wire:
        k = (r["timestep"], r["stationID"])
        assert not hidden[k] & {o["objectID"] for o in r["perceivedObjects"]}
        assert (r["label"] == "object_removal") == bool(r.get("removedObjects"))
        n += r["label"] == "object_removal"
    assert n and {r["stationID"] for r in wire if r["label"] != "benign"} == att
    w = lambda rs: {(r["stationID"], (r["timestep"] + 9) // 10) for r in rs if r["label"] != "benign"}
    assert len(w(wire)) >= 0.8 * len(w(recs))                             # 1 s'lik vade: pencerelerin cogu etiketli kalir
    ldm, _ = ldm_view(wire, wid)
    assert w(ldm) == w(wire) and not any("removedObjects" in r for r in ldm if r["ldmAge"])


def test_t7_not_in_default_plan():
    from inject_offline import make_plan
    assert "object_removal" not in {c for c, _ in make_plan([f"s{i:05d}" for i in range(70)], 42).values()}


def test_t7_due_counts_transmissions_before_hiding():
    """Gizlenmeden once gonderilmis nesne, gizlendigi an degil ETSI kuralinin geldigi an saldiri sayilir (1 s; duran nesne)."""
    def rec(ts, objs, label="benign", removed=()):
        o = [{"objectID": i, "xDistance": x, "yDistance": 0.0, "xSpeed": 0.0, "ySpeed": 0.0, "isMalicious": False} for i, x in objs]
        r = {"timestep": ts, "stationID": 1, "label": label, "perceivedObjects": o, "numberOfPerceivedObjects": len(o),
             "managementContainer": {"referencePosition": {"latitude": 48.85, "longitude": 2.35}},
             "stationDataContainer": {"vehicleData": {"heading": 90.0}}}
        return dict(r, removedObjects=[{"objectID": i, "groundTruthID": i} for i in removed]) if removed else r
    clean = [rec(t, [(7, 20.0), (8, 10.0 + 5 * t)]) for t in range(25)]       # 7 duruyor; 8 her tikte mesaj tetikler
    att = [rec(t, [(8, 10.0 + 5 * t)], "object_removal", [7]) if t >= 5 else clean[t] for t in range(25)]
    honest, _ = thin(clean, [1] * 25, clean)
    wire, _ = thin(att, [1] * 25, clean)
    sent = [r["timestep"] for r in honest if any(o["objectID"] == 7 for o in r["perceivedObjects"])]
    assert sent == [0, 10, 20]
    assert [r["timestep"] for r in wire if r["label"] != "benign"] == [10, 20]


def test_t7_pending_due_dropped_when_object_is_shown_again():
    """Vadesi sessiz tikte gelen nesne, gonderilen ilk mesajda yeniden gosteriliyorsa o mesaj temizdir."""
    def rec(ts, ids, removed=()):
        o = [{"objectID": i, "xDistance": 10.0 * i, "yDistance": 0.0, "xSpeed": 0.0, "ySpeed": 0.0, "isMalicious": False} for i in ids]
        r = {"timestep": ts, "stationID": 1, "label": "object_removal" if removed else "benign", "perceivedObjects": o,
             "numberOfPerceivedObjects": len(o),
             "managementContainer": {"referencePosition": {"latitude": 48.85, "longitude": 2.35}},
             "stationDataContainer": {"vehicleData": {"heading": 90.0}}}
        return dict(r, removedObjects=[{"objectID": i, "groundTruthID": i} for i in removed]) if removed else r
    clean = [rec(t, [1] if t < 3 else [1, 2]) for t in range(12)]             # 2, 3. tikte belirir (vadesi o an)
    att = [rec(t, [1], [2]) if 3 <= t < 6 else clean[t] for t in range(12)]   # 3-5 gizli, 6'da gosterilir
    wire, _ = thin(att, [1] * 12, clean)
    assert [r["timestep"] for r in wire if any(o["objectID"] == 2 for o in r["perceivedObjects"])] == [6]
    assert all(r["label"] == "benign" and "removedObjects" not in r for r in wire)


def test_direction_rule_2d():
    """TS 103 324 md. 6.1.2.4 2d: hiz yonu >= 4 derece degisince dahil; yavas nesnede yon tanimsiz; '2020' surumunde yok."""
    v = lambda sp, deg: (0.0, 0.0, sp * math.cos(math.radians(deg)), sp * math.sin(math.radians(deg)))
    for rules, want in (("ts103324", {1}), ("2020", None)):
        g = GenerationRules(rules)
        assert g.step(0, {1: v(5, 178)}) == {1}
        assert g.step(1, {1: v(5, 181.9)}) is None
        assert g.step(2, {1: v(5, 182)}) == want                      # tam 4 derece, +-180 sinirindan gecer
    g = GenerationRules()
    g.step(0, {1: v(5, 0)})
    assert [g.step(t, {1: v(5, t)}) is not None for t in range(1, 9)] == [False, False, False, True] * 2   # son dahil edilise gore
    g = GenerationRules()
    g.step(0, {1: v(0.3, 0)})
    assert g.step(1, {1: v(0.3, 90)}) is None
    with pytest.raises(ValueError):
        GenerationRules("x")
