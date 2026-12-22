"""
E4: kinematik plausibility (VeReMi/F2MD tipi) + akran dogrulamasi — alici-tarafi, groundTruthID yok.

Mesaj basina 8 ozellik (gonderenin ardisik mesajlari + ayni tikteki akranlarin algisi):
  pos_jump        |p_t - (p_prev + v_prev * dt)|  (m)          -> T2 konum sicramasi
  speed_resid     |speed - |p_t - p_prev| / dt|  (m/s)
  heading_resid   hareket yonu ile bildirilen heading arasi aci (rad; yer degistirme < 0.5 m ise 0)
  acc_resid       |acc - |dspeed| / dt|  (m/s^2)
  msg_dt          ayni gondericinin onceki mesajina gore generationDeltaTime farki (s)
  self_corrob     beni gormesi beklenen akranlardan (matching.TimestepView.sees) bildirdigim pozda nesne raporlayanlarin orani
  self_resid      akranlarin bana en yakin nesne raporu ile bildirdigim poz arasi mesafe (m; beklenen akran yoksa 0)
  n_exp_peers     beni gormesi beklenen akran sayisi
Ilk mesajda kinematik ozellikler 0. Replay (bayat icerik, guncel zaman) akran dogrulamasinda, Sybil takma adi
(kimse gormuyor) self_corrob'da, T2 hem pos_jump hem self_corrob'da gorunur olmali (E4 sorusu).
"""

import math
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from matching import EXPECT_RANGE_M, LAMBDA_V, TimestepView
from world_frame import MATCHING, ego_to_world_xy

PLAUS_COLS = ["pos_jump", "speed_resid", "heading_resid", "acc_resid", "msg_dt",
              "self_corrob", "self_resid", "n_exp_peers"]
_GDT_MOD = 65536


def _gdt_dt(prev: int, cur: int) -> float:
    d = (cur - prev) % _GDT_MOD
    return d / 1000.0


def _kinematics(records: List[dict]) -> Dict[Tuple[int, int], List[float]]:
    out = {}
    by_st = defaultdict(list)
    for r in records:
        by_st[r["stationID"]].append(r)
    for st, rs in by_st.items():
        rs.sort(key=lambda r: r["timestep"])
        prev = None
        for r in rs:
            rp = r["managementContainer"]["referencePosition"]
            vd = r["stationDataContainer"]["vehicleData"]
            X, Y = ego_to_world_xy(rp["latitude"], rp["longitude"], vd["heading"], 0.0, 0.0)
            yaw = math.radians((90.0 - vd["heading"]) % 360.0)
            cur = (X, Y, vd["speed"], yaw, vd["acceleration"], r["generationDeltaTime"])
            f = [0.0] * 5
            if prev is not None:
                dt = _gdt_dt(prev[5], cur[5])
                f[4] = dt
                if 0 < dt < 5.0:
                    px = prev[0] + prev[2] * math.cos(prev[3]) * dt
                    py = prev[1] + prev[2] * math.sin(prev[3]) * dt
                    f[0] = math.hypot(X - px, Y - py)
                    disp = math.hypot(X - prev[0], Y - prev[1])
                    f[1] = abs(vd["speed"] - disp / dt)
                    if disp > 0.5:
                        mv = math.atan2(Y - prev[1], X - prev[0])
                        f[2] = abs((mv - yaw + math.pi) % (2 * math.pi) - math.pi)
                    f[3] = abs(vd["acceleration"] - abs(vd["speed"] - prev[2]) / dt)
            out[(r["timestep"], st)] = f
            prev = cur
    return out


def _corroboration(recs: List[dict], gate_m: float) -> Dict[int, List[float]]:
    view = TimestepView(recs)
    out = {}
    for st in view.stations:
        if st in view.rsu:                                   # yol kenari birimini kimse nesne olarak bildirmez: beklenen tanik yok
            out[st] = [1.0, 0.0, 0.0]
            continue
        me = view.self_pv[st]
        exp, hit, best = 0, 0, math.inf
        for p in view.stations:
            if p == st:
                continue
            if not view.sees(p, me[None, :2])[0]:
                continue
            exp += 1
            o = view.objs[p]
            if len(o) == 0:
                continue
            dp = np.hypot(o[:, 0] - me[0], o[:, 1] - me[1])
            dv = np.hypot(o[:, 2] - me[2], o[:, 3] - me[3])
            best = min(best, float(dp.min()))
            if float((dp + LAMBDA_V * dv).min()) <= gate_m:
                hit += 1
        out[st] = [hit / exp if exp else 1.0,
                   (min(best, EXPECT_RANGE_M) if exp else 0.0),
                   float(exp)]
    return out


def plausibility_for_records(records: List[dict]) -> Dict[Tuple[int, int], List[float]]:
    """Bir senaryonun kayitlari -> {(timestep, stationID): PLAUS_COLS degerleri}."""
    kin = _kinematics(records)
    by_ts = defaultdict(list)
    for r in records:
        by_ts[r["timestep"]].append(r)
    gate = MATCHING["gate_m"]
    out = {}
    for ts, recs in by_ts.items():
        cor = _corroboration(recs, gate)
        for r in recs:
            k = (ts, r["stationID"])
            out[k] = kin.get(k, [0.0] * 5) + cor.get(r["stationID"], [1.0, 0.0, 0.0])
    return out
