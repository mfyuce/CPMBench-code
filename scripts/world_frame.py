"""
Ortak dunya cercevesi ve tutarlilik ozelligi (tek kaynak).

Eskiden `feature_extractor._compute_consistency` ve
`gnn_models.build_scenario_graph_sequence` ayni hesabi ayri ayri kopyaliyordu ve
farkli araclarin ego cercevesindeki (x, y) degerlerini dogrudan cikariyordu
(audit A3: benign medyan uyusmazlik 46.7 m; ortak cercevede 1.6 m).

Donusum (audit/frame.py): gonderenin referencePosition + heading'inden ENU.
"""

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Tuple

import numpy as np

FEATURE_VERSION = "consistency_world_v3"   # onbellek anahtarlarina girer (matching_tag ile birlikte)

# Eslestirme modu (E2): "deployable" = alici-tarafi Macar eslestirmesi (varsayilan, groundTruthID yok);
# "oracle" = groundTruthID eslesmesi (yalniz karsilastirma). train_eval --matching/--match-gate ile ayarlanir.
MATCHING = {"mode": "deployable", "gate_m": 4.0, "features": "base", "acc_resid": "abs"}   # features: base | plaus (E4)


def set_matching(mode: str, gate_m: float = 4.0):
    if mode not in ("deployable", "oracle"):
        raise ValueError(f"matching mode: {mode!r}")
    MATCHING["mode"], MATCHING["gate_m"] = mode, float(gate_m)


def set_acc_resid(mode: str):
    """acc_resid tanimi: "abs" = |acc - |dv|/dt| (varsayilan, R1 ana kosulari); "signed" = |acc - dv/dt|."""
    if mode not in ("abs", "signed"):
        raise ValueError(f"acc_resid: {mode!r}")
    MATCHING["acc_resid"] = mode


def matching_tag() -> str:
    m = MATCHING
    return (f"{FEATURE_VERSION}|{m['mode']}" + (f"|g{m['gate_m']:g}" if m["mode"] == "deployable" else "")
            + ("" if m.get("features", "base") == "base" else f"|{m['features']}")
            + ("" if m.get("acc_resid", "abs") == "abs" else f"|acc={m['acc_resid']}"))

_R = 6378137.0
_LON0, _LAT0 = 2.3522, 48.8566             # cp_scenario_gen Paris izdusumu orijini
_COS_LAT0 = math.cos(math.radians(_LAT0))


def latlon_to_en(lat: float, lon: float) -> Tuple[float, float]:
    """Sentetik Paris izdusumu: (lat, lon) -> (dogu, kuzey) metre."""
    return (math.radians(lon - _LON0) * _R * _COS_LAT0, math.radians(lat - _LAT0) * _R)


def en_to_latlon(e: float, n: float) -> Tuple[float, float]:
    """latlon_to_en'in tersi (Paris izdusumu; enjektorde kendi pozunu kaydirma, E10.4)."""
    return _LAT0 + math.degrees(n / _R), _LON0 + math.degrees(e / (_R * _COS_LAT0))


def ego_yaw(heading_deg: float) -> float:
    """ETSI heading (kuzeyden saat yonu) -> ENU duzleminde x ekseni yonu (rad)."""
    return math.radians((90.0 - heading_deg) % 360.0)


def ego_to_world_xy(lat: float, lon: float, heading_deg: float,
                    x: float, y: float) -> Tuple[float, float]:
    e, n = latlon_to_en(lat, lon)
    yaw = ego_yaw(heading_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    return e + x * c - y * s, n + x * s + y * c


def world_to_ego_xy(lat: float, lon: float, heading_deg: float,
                    X: float, Y: float) -> Tuple[float, float]:
    """ego_to_world_xy'nin tersi (ortak cerceve (X, Y) -> gondericinin ego cercevesi)."""
    e, n = latlon_to_en(lat, lon)
    yaw = ego_yaw(heading_deg)
    dx, dy = X - e, Y - n
    c, s = math.cos(yaw), math.sin(yaw)
    return dx * c + dy * s, -dx * s + dy * c


def object_world_xy(rec: dict, obj: dict) -> Tuple[float, float]:
    """Nesnenin ego-cerceve (xDistance, yDistance) konumunu ortak (ENU, m) cerceveye cevirir."""
    rp = rec["managementContainer"]["referencePosition"]
    heading = rec["stationDataContainer"]["vehicleData"]["heading"]
    return ego_to_world_xy(rp["latitude"], rp["longitude"], heading,
                           obj["xDistance"], obj["yDistance"])


def consistency_and_edges(recs: List[dict]):
    """Tek zaman adimi -> (tutarlilik {st: (mean_agr, min_agr, pos_res)}, algi kenarlari [(A, B)]).
    Mod MATCHING'e gore: deployable (matching.py) ya da oracle (groundTruthID)."""
    recs = list(recs)
    if MATCHING["mode"] == "deployable":
        from matching import TimestepView, match_pairs, consistency_from_view, edges_from_view
        view = TimestepView(recs)
        g = MATCHING["gate_m"]
        return (consistency_from_view(view, g, match_pairs(view, g)), edges_from_view(view, g))
    edges = []
    sts = {r["stationID"] for r in recs}
    for r in recs:
        for o in r["perceivedObjects"]:
            d = o.get("groundTruthID")
            if d and d in sts and d != r["stationID"]:
                edges.append((r["stationID"], d))
    return _oracle_consistency(recs), edges


def consistency_for_timestep(recs: Iterable[dict]) -> Dict[int, Tuple[float, float, float]]:
    return consistency_and_edges(list(recs))[0]


def _oracle_consistency(recs: Iterable[dict]) -> Dict[int, Tuple[float, float, float]]:
    """
    ORACLE: eslesme groundTruthID ile (yalniz karsilastirma); mesafe ortak dunya cercevesinde.
    """
    station_objs: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for r in recs:
        m = {}
        for o in r["perceivedObjects"]:
            oid = o.get("groundTruthID") or o["objectID"]
            m[oid] = object_world_xy(r, o)
        station_objs[r["stationID"]] = m

    out: Dict[int, Tuple[float, float, float]] = {}
    for st, mine in station_objs.items():
        agreements, variances = [], []
        for oid, (mx, my) in mine.items():
            others = [
                math.hypot(oo[oid][0] - mx, oo[oid][1] - my)
                for ost, oo in station_objs.items() if ost != st and oid in oo
            ]
            if others:
                agreements.append(1.0)
                variances.append(float(np.mean(others)))
            else:
                agreements.append(0.0)
                variances.append(0.0)
        out[st] = (
            float(np.mean(agreements)) if agreements else 1.0,
            float(np.min(agreements)) if agreements else 1.0,
            float(np.mean(variances)) if variances else 0.0,
        )
    return out


def consistency_for_records(records: Iterable[dict]) -> Dict[tuple, dict]:
    """Bir senaryonun tum kayitlari -> {(sid, ts, station): {mean_agreement,...}}."""
    by_ts = defaultdict(list)
    for r in records:
        by_ts[(r["scenarioID"], r["timestep"])].append(r)
    res = {}
    for (sid, ts), recs in by_ts.items():
        for st, (a, mn, v) in consistency_for_timestep(recs).items():
            res[(sid, ts, st)] = {"mean_agreement": a, "min_agreement": mn, "pos_variance": v}
    return res
