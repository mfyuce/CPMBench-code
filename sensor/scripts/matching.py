"""
Alici-tarafi nesne eslestirme (E2): groundTruthID KULLANMADAN tutarlilik ve graf kenarlari.

Girdi yalniz alicinin gorebilecegi alanlar: gonderenin referencePosition, heading, hiz, generationDeltaTime;
nesnenin goreli konum/hizi. Adimlar (revision_plan.md E2):
  1. Nesneler ve gonderenlerin kendisi ortak dunya cercevesine (world_frame); mesaj zamani farki sabit hizla duzeltilir.
  2. Gonderen ciftleri arasinda Macar algoritmasi; maliyet = |dp| + LAMBDA_V * |dv|, kapi `gate_m` (validation'da secilir).
  3. Kenar A->B: A'nin bir nesnesi B'nin kendi bildirdigi konum/hiza kapidan gecerse.
  4. Tutarlilik: "gormesi beklenen" akranlar icinde eslesme orani + eslesme artigi. Beklenti (`TimestepView.sees`): sensor setli kayitta nesne
     akranin ILAN ETTIGI algi bolgelerinden birinde; R1 kaydinda (montaj ve gorus acisi yok) akrandan en cok EXPECT_RANGE_M uzakta.
Oracle (groundTruthID) yalniz `oracle_match_quality` icinde, OLCUM icin.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from sensor_cover import BODY_M, Coverage
from world_frame import ego_to_world_xy, ego_yaw

LAMBDA_V = 0.5          # s; hiz farkinin maliyetteki agirligi (1 m/s ~ 0.5 m)
DEFAULT_GATE_M = 4.0    # E2 taramasi: 1/2/4/8 m; nihai deger validation'da
EXPECT_RANGE_M = 80.0   # R1 kaydinda akranin bir nesneyi "gormesi beklenir" yaricapi (sensor menzili); sensorlu kayitta ilan edilen bolge
_GDT_MOD = 65536


def _signed_gdt_diff(ref: int, gdt: int) -> float:
    d = (ref - gdt) % _GDT_MOD
    if d >= _GDT_MOD // 2:
        d -= _GDT_MOD
    return d / 1000.0


RSU_STATION_TYPE = 15       # ETSI StationType roadSideUnit; R1 kaydinda `stationType` alani yok


class TimestepView:
    """Tek zaman adiminda alicinin gordugu her sey, dunya cercevesinde ve ortak zamana tasinmis."""

    def __init__(self, recs: List[dict]):
        self.stations: List[int] = []
        self.self_pv: Dict[int, np.ndarray] = {}         # st -> [X, Y, vX, vY]
        self.objs: Dict[int, np.ndarray] = {}            # st -> (n, 4)
        self.body: Dict[int, np.ndarray] = {}            # st -> (n,) nesnenin yaklasik yari boyu (m), sinifindan
        self.region: Dict[int, tuple] = {}               # st -> (Coverage, cos, sin); yalniz sensor setli kayit
        self.rsu: set = set()                            # yol kenari birimleri: tanik olurlar, kimse onlari nesne olarak bildirmez
        gdts = [r["generationDeltaTime"] for r in recs]
        ref = int(np.median(gdts)) if gdts else 0
        for r in recs:
            st = r["stationID"]
            if st in self.self_pv:                       # ayni tikte ikinci mesaj (beklenmez): ilkini tut
                continue
            if r.get("stationType") == RSU_STATION_TYPE:
                self.rsu.add(st)
            rp = r["managementContainer"]["referencePosition"]
            vd = r["stationDataContainer"]["vehicleData"]
            yaw = ego_yaw(vd["heading"])
            c, s = math.cos(yaw), math.sin(yaw)
            dt = _signed_gdt_diff(ref, r["generationDeltaTime"])
            X0, Y0 = ego_to_world_xy(rp["latitude"], rp["longitude"], vd["heading"], 0.0, 0.0)
            v = vd["speed"]
            self.self_pv[st] = np.array([X0 + v * c * dt, Y0 + v * s * dt, v * c, v * s])
            if any(q.get("mount_x") is not None for q in r.get("sensors") or ()):
                self.region[st] = (Coverage(r["sensors"]), c, s)
            rows = []
            for o in r["perceivedObjects"]:
                X, Y = ego_to_world_xy(rp["latitude"], rp["longitude"], vd["heading"],
                                       o["xDistance"], o["yDistance"])
                vX = o["xSpeed"] * c - o["ySpeed"] * s
                vY = o["xSpeed"] * s + o["ySpeed"] * c
                rows.append([X + vX * dt, Y + vY * dt, vX, vY])
            self.objs[st] = np.array(rows, dtype=float).reshape(-1, 4)
            self.body[st] = np.array([BODY_M.get(o.get("objectClassification"), 0.0) for o in r["perceivedObjects"]], dtype=float)
            self.stations.append(st)

    def sees(self, p: int, xy: np.ndarray, body=BODY_M["vehicle"]) -> np.ndarray:
        """p'nin dunya cercevesindeki noktalardan (n, 2) hangilerini gormesi beklenir (ortulme bilinmez)."""
        dx, dy = xy[:, 0] - self.self_pv[p][0], xy[:, 1] - self.self_pv[p][1]
        if p not in self.region:
            return np.hypot(dx, dy) <= EXPECT_RANGE_M
        cov, c, s = self.region[p]
        return cov.sees(np.stack([dx * c + dy * s, -dx * s + dy * c], 1), body)


def _cost(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    dp = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    dv = np.hypot(a[:, None, 2] - b[None, :, 2], a[:, None, 3] - b[None, :, 3])
    return dp + LAMBDA_V * dv, dp


def match_pairs(view: TimestepView, gate_m: float = DEFAULT_GATE_M):
    """Gonderen ciftleri arasi 1-1 eslesmeler: {(A, B): [(i, j, dp), ...]} (A<B)."""
    out = {}
    sts = view.stations
    for ai in range(len(sts)):
        for bi in range(ai + 1, len(sts)):
            A, B = sts[ai], sts[bi]
            oa, ob = view.objs[A], view.objs[B]
            if len(oa) == 0 or len(ob) == 0:
                continue
            C, DP = _cost(oa, ob)
            r, c = linear_sum_assignment(C)
            keep = C[r, c] <= gate_m
            if keep.any():
                out[(A, B)] = [(int(i), int(j), float(DP[i, j])) for i, j in zip(r[keep], c[keep])]
    return out


def edges_from_view(view: TimestepView, gate_m: float = DEFAULT_GATE_M) -> List[Tuple[int, int]]:
    """A->B: A'nin bir nesnesi B'nin kendi bildirdigi poza kapidan geciyor. B yol kenari birimi olamaz: algilanan nesne degildir."""
    edges = []
    for A in view.stations:
        oa = view.objs[A]
        if len(oa) == 0:
            continue
        for B in view.stations:
            if B == A or B in view.rsu:
                continue
            C, _ = _cost(oa, view.self_pv[B][None, :])
            if C.min() <= gate_m:
                edges.append((A, B))
    return edges


def consistency_from_view(view: TimestepView, gate_m: float = DEFAULT_GATE_M,
                          pairs=None) -> Dict[int, Tuple[float, float, float]]:
    """{st: (mean_agreement, min_agreement, pos_residual)} — world_frame ile ayni sema.

    Nesne basina: beklenen akranlar = nesneyi gormesi beklenen (`view.sees`) diger gondericiler.
    agreement(o) = o ile eslesen beklenen akran orani; artik = eslesmelerin ortalama konum farki.
    Beklenen akrani olmayan nesneler orana girmez (eskiden 'goren yok' = 0 sayiliyordu: menzil yanliligi).
    """
    if pairs is None:
        pairs = match_pairs(view, gate_m)
    matched: Dict[Tuple[int, int], Dict[int, float]] = {}     # (st, i) -> {peer: dp}
    for (A, B), ms in pairs.items():
        for i, j, dp in ms:
            matched.setdefault((A, i), {})[B] = dp
            matched.setdefault((B, j), {})[A] = dp
    out = {}
    pos = {st: view.self_pv[st][:2] for st in view.stations}
    for st in view.stations:
        agr, res = [], []
        sees = {p: view.sees(p, view.objs[st][:, :2], view.body[st]) for p in view.stations if p != st} if len(view.objs[st]) else {}
        for i, o in enumerate(view.objs[st]):
            exp = [p for p in view.stations if p != st and sees[p][i]]
            # nesne bir akranin kendisiyse o akran onu "gormez" (kendini raporlamaz)
            exp = [p for p in exp if np.hypot(*(pos[p] - o[:2])) > gate_m]
            if not exp:
                continue
            m = matched.get((st, i), {})
            hit = [p for p in exp if p in m]
            agr.append(len(hit) / len(exp))
            if hit:
                res.append(float(np.mean([m[p] for p in hit])))
        out[st] = (float(np.mean(agr)) if agr else 1.0,
                   float(np.min(agr)) if agr else 1.0,
                   float(np.mean(res)) if res else 0.0)
    return out


def oracle_match_quality(recs: List[dict], view: TimestepView, pairs) -> Tuple[int, int, int]:
    """(TP, FP, FN) — eslesme dogrulugu groundTruthID ile; YALNIZ OLCUM. recs annotation birlesik olmali."""
    gt = {}
    for r in recs:
        st = r["stationID"]
        if st not in gt:
            gt[st] = [o.get("groundTruthID") for o in r["perceivedObjects"]]
    tp = fp = 0
    for (A, B), ms in pairs.items():
        for i, j, _ in ms:
            ga, gb = gt[A][i], gt[B][j]
            if ga is not None and ga == gb:
                tp += 1
            else:
                fp += 1
    true_pairs = 0
    sts = view.stations
    for ai in range(len(sts)):
        for bi in range(ai + 1, len(sts)):
            a = {g for g in gt[sts[ai]] if g is not None}
            b = {g for g in gt[sts[bi]] if g is not None}
            true_pairs += len(a & b)
    return tp, fp, max(0, true_pairs - tp)
