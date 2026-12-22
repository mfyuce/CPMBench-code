"""
R1 replay ek deneyi (cpmbench_audit docs/R1_replay_gecikme.md, sonuctan once): gecikmeye duyarli tutarlilik.

Gonderen s, tik t: s'nin t'deki mesaji diger gonderenlerin t - L'deki mesajlariyla karsilastirilir (L = 5, 10, 20 tik). s'nin kendi gecmis
mesajlari kullanilmaz. Tanimlar matching.py ile ayni (beklenen akran 80 m, nesnenin kendisi olan akran haric, Macar eslestirme, kapi 4 m).
Gecikmeli karsilastirmada s'nin icerigi zamanca kaydirilmaz (generationDeltaTime t - L gorunumunun referansina esitlenir): bayat icerik
akranlarin gecmisiyle eslesir, guncel icerik eslesmez. Yalniz yayimlanan alanlar okunur.
"""
from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np
from scipy.optimize import linear_sum_assignment

from matching import TimestepView, _cost, EXPECT_RANGE_M

LAGS = (5, 10, 20)
LAG_COLS = ["lag_agreement", "lag_gain", "self_lag_gain"]


def _agr_see(view: TimestepView, st: int, gate: float):
    """(agr, see): s'nin nesnelerinin beklenen akranlarla eslesme orani ortalamasi; s'nin pozuna kapidan gecen nesnesi olan akran orani."""
    pos = {p: view.self_pv[p][:2] for p in view.stations}
    oa = view.objs[st]
    peers = [p for p in view.stations if p != st]
    match = {}
    for p in peers:
        ob = view.objs[p]
        if len(oa) == 0 or len(ob) == 0:
            continue
        C, _ = _cost(oa, ob)
        r, c = linear_sum_assignment(C)
        match[p] = {int(i) for i, j in zip(r, c) if C[i, j] <= gate}
    agr = []
    for i, o in enumerate(oa):
        exp = [p for p in peers if gate < np.hypot(*(pos[p] - o[:2])) <= EXPECT_RANGE_M]
        if exp:
            agr.append(sum(i in match.get(p, ()) for p in exp) / len(exp))
    me = view.self_pv[st]
    near = [p for p in peers if np.hypot(*(pos[p] - me[:2])) <= EXPECT_RANGE_M]
    seen = [p for p in near if len(view.objs[p]) and _cost(view.objs[p], me[None, :])[0].min() <= gate]
    return (float(np.mean(agr)) if agr else 1.0), (len(seen) / len(near) if near else 1.0)


def lag_for_records(records: Iterable[dict], gate: float = 4.0, lags=LAGS) -> Dict[tuple, List[float]]:
    """{(ts, st): [lag_agreement, lag_gain, self_lag_gain]}."""
    by = defaultdict(list)
    for r in records:
        by[r["timestep"]].append(r)
    out = {}
    for ts, recs in by.items():
        v0 = TimestepView(recs)
        base = {st: _agr_see(v0, st, gate) for st in v0.stations}
        best = {st: list(base[st]) for st in v0.stations}
        for L in lags:
            past = by.get(ts - L)
            if not past:
                continue
            ref = int(np.median([r["generationDeltaTime"] for r in past]))
            for r in recs:
                st = r["stationID"]
                if st not in best:
                    continue
                me = dict(r, generationDeltaTime=ref)            # icerik oldugu gibi, t - L zamaninda sayilir
                v = TimestepView([me] + [q for q in past if q["stationID"] != st])
                a, s = _agr_see(v, st, gate)
                best[st][0] = max(best[st][0], a)
                best[st][1] = max(best[st][1], s)
        for st in v0.stations:
            a0, s0 = base[st]
            out[(ts, st)] = [best[st][0], best[st][0] - a0, best[st][1] - s0]
    return out
