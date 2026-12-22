"""
R1 graf denetimi (e): bir T3 (object_pos_falsification) mesajinin uctan uca izi, degerlerle.

CARLA dunya gercegi (truth/*.truth.jsonl) -> temiz CPM nesnesi (clean/) -> enjekte CPM nesnesi (v3_t3fix) -> ortak dunya cercevesi
-> eslestirme (matching, kapi 4 m) -> tutarlilik + algi kenarlari -> build_scenario_graph_sequence anlik goruntusu (x satiri, kenarlar,
edge_attr, pencere etiketi/maskesi). Z-skor egitim istatistikleriyle sonradan uygulanir (normalize_gnn_sequences); burada ham tensor.

  python t3_iz.py --e1 WORK/e1_v3 --sid s00014 [--station 884] [--ts 300]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from annotations import read_scenario
import gnn_models as gm
from matching import TimestepView, _cost, consistency_from_view, edges_from_view, match_pairs
from plausibility import PLAUS_COLS
from world_frame import MATCHING, latlon_to_en, object_world_xy

BASE_COLS = ["speed", "sin_head", "cos_head", "accel", "length", "n_obj", "dist_mean", "dist_std", "dist_max", "dist_min",
             "spd_mean", "spd_std", "spd_max", "conf_mean", "conf_min", "frac_vehicle", "frac_unknown",
             "mean_agree", "min_agree", "pos_resid"]


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e1", required=True, type=Path)
    p.add_argument("--data", default="v3_t3fix")
    p.add_argument("--sid", required=True)
    p.add_argument("--station", type=int)
    p.add_argument("--ts", type=int)
    a = p.parse_args(argv)
    MATCHING.update({"mode": "deployable", "gate_m": 4.0, "features": "plaus"})
    path = a.e1 / a.data / f"{a.sid}.jsonl"
    recs = read_scenario(path)
    clean = {(r["timestep"], r["stationID"]): r for r in jl(a.e1 / "clean" / f"{a.sid}.jsonl")}
    truth = {t["timestep"]: {x["id"]: x for x in t["actors"]} for t in jl(a.e1 / "truth" / f"{a.sid}.truth.jsonl")}
    by = {}
    for r in recs:
        by.setdefault(r["timestep"], []).append(r)

    # secim: snapshot tikinde saldirgan mesaj, sahte nesnesinin gercek araci baska bir CP aracinca da goruluyor
    cand = None
    for ts in sorted(by):
        if ts % gm.SNAPSHOT_STRIDE or (a.ts is not None and ts != a.ts):
            continue
        for r in by[ts]:
            if r["label"] == "benign" or (a.station and r["stationID"] != a.station):
                continue
            for k, o in enumerate(r["perceivedObjects"]):
                if not o.get("isMalicious"):
                    continue
                g = o.get("groundTruthID")
                seen = [q["stationID"] for q in by[ts] if q["stationID"] != r["stationID"] and q["label"] == "benign"
                        and any(oo.get("groundTruthID") == g for oo in q["perceivedObjects"])]
                if seen and cand is None:
                    cand = (ts, r, k, g, seen)
    if cand is None:
        raise SystemExit("uygun T3 mesaji bulunamadi")
    ts, r, k, g, seen = cand
    st = r["stationID"]
    o = r["perceivedObjects"][k]
    print(f"# {a.sid} ts={ts} saldirgan istasyon={st}, nesne indeksi {k}, groundTruthID={g}, ayni araci goren benign CP: {seen}")

    # 1. CARLA dunya gercegi (CARLA x ~ ENU dogu, CARLA y ~ ENU kuzey; Paris izdusumu, bkz. world_frame)
    T = truth[ts]
    print("\n## 1. CARLA dunya gercegi")
    print(f"gonderici {st}: x={T[st]['x']}, y={T[st]['y']}, yaw={T[st]['yaw']}")
    print(f"hedef arac {g} (cp={T[g]['cp']}): x={T[g]['x']}, y={T[g]['y']}, v=({T[g]['vx']}, {T[g]['vy']})")
    print(f"gercek mesafe: {math.dist((T[st]['x'], T[st]['y']), (T[g]['x'], T[g]['y'])):.2f} m")

    # 2. temiz CPM
    c = clean[(ts, st)]
    co = next(x for x in c["perceivedObjects"] if x["objectID"] == o["objectID"])
    cw = object_world_xy(c, co)
    rp = c["managementContainer"]["referencePosition"]
    print("\n## 2. temiz CPM (enjeksiyon oncesi)")
    print(f"gonderici referencePosition ENU = {tuple(round(v, 2) for v in latlon_to_en(rp['latitude'], rp['longitude']))}, "
          f"heading = {c['stationDataContainer']['vehicleData']['heading']}")
    print(f"nesne ego (x, y) = ({co['xDistance']}, {co['yDistance']}), hiz ({co['xSpeed']}, {co['ySpeed']})")
    print(f"nesne dunya ENU = ({cw[0]:.2f}, {cw[1]:.2f}); gercege fark = {math.dist(cw, (T[g]['x'], T[g]['y'])):.2f} m")

    # 3. enjekte CPM
    ow = object_world_xy(r, o)
    print("\n## 3. enjekte CPM (v3_t3fix, annotation birlesik)")
    print(f"etiket = {r['label']}, nesne isMalicious={o.get('isMalicious')}, attackType={o.get('attackType')}")
    print(f"nesne ego (x, y) = ({o['xDistance']}, {o['yDistance']}) [temiz: ({co['xDistance']}, {co['yDistance']})]; "
          f"ego menzil {math.hypot(o['xDistance'], o['yDistance']):.2f} m")
    print(f"nesne dunya ENU = ({ow[0]:.2f}, {ow[1]:.2f}); gercege fark = {math.dist(ow, (T[g]['x'], T[g]['y'])):.2f} m; "
          f"diger alanlar degisti mi: {[f for f in co if co[f] != o.get(f) and f not in ('xDistance', 'yDistance')]}")

    # 4. eslestirme
    rs = by[ts]
    view = TimestepView(rs)
    pairs = match_pairs(view, 4.0)
    print("\n## 4. eslestirme (Macar, maliyet |dp| + 0.5 |dv|, kapi 4 m)")
    for q in seen:
        qo = next(i for i, oo in enumerate(next(x for x in rs if x["stationID"] == q)["perceivedObjects"])
                  if oo.get("groundTruthID") == g)
        C, DP = _cost(view.objs[st][k:k + 1], view.objs[q][qo:qo + 1])
        key, flip = ((st, q), False) if st < q else ((q, st), True)
        ms = pairs.get(key, [])
        hit = [m for m in ms if (m[1] if flip else m[0]) == k]
        print(f"akran {q}: ayni aracin bildirimi dunya ENU = ({view.objs[q][qo, 0]:.2f}, {view.objs[q][qo, 1]:.2f}); "
              f"dp = {DP[0, 0]:.2f} m, maliyet {C[0, 0]:.2f} -> {'ESLESTI' if hit else 'eslesmedi'}"
              + (f" (nesne {k} -> {hit[0][0] if flip else hit[0][1]})" if hit else ""))

    # 5. tutarlilik ve kenarlar
    cons = consistency_from_view(view, 4.0, pairs)
    E = edges_from_view(view, 4.0)
    print("\n## 5. tutarlilik ve algi kenarlari (bu tik)")
    print(f"{st}: mean_agree={cons[st][0]:.3f}, min_agree={cons[st][1]:.3f}, pos_resid={cons[st][2]:.3f}")
    print(f"benign ortalama mean_agree (bu tik): {np.mean([v[0] for s, v in cons.items() if s != st]):.3f}")
    print(f"giden kenarlar {st}->: {[b for x, b in E if x == st]}; gelen ->{st}: {[x for x, b in E if b == st]}; "
          f"tum kenarlar: {E}")

    # 6. modele giren anlik goruntu
    cols = BASE_COLS + list(PLAUS_COLS)
    for mode, th in (("perception", 100.0), ("proximity", 50.0)):
        seq = gm.build_scenario_graph_sequence(path, cols, edge_mode=mode, proximity_threshold_m=th)
        sn = seq["snapshots"][ts // gm.SNAPSHOT_STRIDE]
        i = seq["station_ids"].index(st)
        print(f"\n## 6. modele giren anlik goruntu (edge_mode={mode}, {th:g} m; ham, z-skor oncesi), snap.ts={sn.ts}")
        if mode == "perception":
            print(f"istasyonlar {seq['station_ids']}, dugum indeksi {i}, x boyutu {tuple(sn.x.shape)}")
            print("x[i] = " + ", ".join(f"{n}={v:.3f}" for n, v in zip(cols, sn.x[i].tolist())))
            print(f"pencere etiketi y_w[i]={int(sn.y_w[i])}, maske={bool(sn.mask_w[i])}, dugum etiketi={int(sn.y[i])}")
        ei = sn.edge_index
        sid = seq["station_ids"]
        inc = [(sid[s], sid[d]) for s, d in ei.t().tolist() if d == i]
        print(f"kenar sayisi {ei.size(1)}; i'ye gelen (mesaj kaynaklari): {[s for s, _ in inc]}")
        for j, (s_, d_) in enumerate(ei.t().tolist()):
            if d_ == i:
                print(f"  edge_attr {sid[s_]}->{st}: " + ", ".join(f"{v:.3f}" for v in sn.edge_attr[j].tolist())
                      + "  (|dhiz|, |dyon|, |divme|, |dmean_agree|)")


if __name__ == "__main__":
    main()
