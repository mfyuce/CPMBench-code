"""
Sensor deneyi plani (S1 4.4, S1i bolum 2 ve 4): 648 sahnenin dengeli saldiri plani, katmanli bolme, karisik egitimde kosul atamasi.
Yalniz kimlik ve tohumdan hesaplanir; CARLA, veri ya da sonuc okumaz.

  python scripts/sensor_plan.py attacks --scenes scenes.csv --out plan.csv            # scenes.csv: scenario_id,town
  python scripts/sensor_plan.py conditions --plan plan.csv --seed 42 --out kosul_s42.csv

Saldirganlar yalniz 8 cekirdek arac icindendir ve planda sabittir (`attacker_ranks`): butun kollarda ve 8/38 gonderende ayni araclar.
Karisik filodaki donanimlari (`attacker_hw`) her kasaba x sinif x oran hucresinde filo payiyla (3/3/2) birebir aynidir; donanim, saldirgani
ele vermez. Egitim/val/test bolmesi tohuma gore degistigi icin bolme icinde denge ancak yaklasiktir: `conditions` bunu da 0.60 kapisindan gecirir.

`attacks` ciktisi inject_offline'in --plan girdisidir (fazla sutunlar orada yok sayilir). `conditions` kapidan gecmezse dosya yazmaz.
"""
import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

RATIOS = (0.125, 0.25, 0.5)
BENIGN = "benign_only"
# sinif -> saldiri adlari (hiz sahteciliginin iki alt turu tek siniftir, S1i bolum 1)
CLASSES = {BENIGN: (BENIGN,), "ghost_vehicle": ("ghost_vehicle",), "position_falsification": ("position_falsification",),
           "object_pos_falsification": ("object_pos_falsification",), "replay": ("replay",), "sybil": ("sybil",),
           "coordinated_fdi": ("coordinated_fdi",), "object_removal": ("object_removal",),
           "object_speed": ("object_speed_inconsistent", "object_speed_consistent")}
CLASS_OF = {a: c for c, v in CLASSES.items() for a in v}
CONDITIONS = ("day", "night", "rain", "fog")
GATE_AUC = 0.60                                   # S1 4.2
FIELDS = ["scenario_id", "town", "attack_class", "attack_type", "attacker_ratio", "attacker_ranks", "attacker_hw"]
N_CORE, HW_SEED = 8, 2026                         # HW_SEED: sensor_model.py build --seed varsayilani; inject_offline uyusmayi denetler


def _cells(cls):
    """Sinifin (saldiri adi, oran) hucreleri."""
    return [(a, r) for a in CLASSES[cls] for r in ((0.0,) if cls == BENIGN else RATIOS)]


def core_hardware(sid, hw_seed=HW_SEED):
    from sensor_model import assign_hardware
    return assign_hardware("MIX", N_CORE, sid, hw_seed)


def choose_attackers(rows, seed=42, hw_seed=HW_SEED):
    """Satirlara attacker_ranks / attacker_hw ekler. (kasaba, sinif, oran) hucresinde her donanimin saldirgan olma orani esit (= oran)."""
    from attack_injector import n_attackers_for
    cells = defaultdict(list)
    for r in rows:
        r["attacker_ranks"] = r["attacker_hw"] = ""
        if r["attack_class"] != BENIGN:
            cells[(r["town"], r["attack_class"], float(r["attacker_ratio"]))].append(r)
    for key in sorted(cells):
        cell = sorted(cells[key], key=lambda r: r["scenario_id"])
        rng = random.Random(f"{seed}:saldirgan:{key}")
        hw = [core_hardware(r["scenario_id"], hw_seed) for r in cell]
        n = n_attackers_for(key[2], N_CORE)
        want = Counter(h for x in hw for h in x)
        if any(v * n % N_CORE for v in want.values()):
            raise ValueError(f"{key}: {len(cell)} sahnede donanim tam dengelenemiyor")
        deck = [h for h in sorted(want) for _ in range(want[h] * n // N_CORE)]
        for _ in range(100000):                                       # sahnedeki arac sayisini asan dagitim yeniden cekilir
            rng.shuffle(deck)
            hands = [Counter(deck[i * n:(i + 1) * n]) for i in range(len(cell))]
            if all(hand[h] <= x.count(h) for hand, x in zip(hands, hw) for h in hand):
                break
        else:
            raise ValueError(f"{key}: dagitim bulunamadi")
        for r, hand, x in zip(cell, hands, hw):
            pick = sorted(k for h in sorted(hand) for k in rng.sample([i for i, v in enumerate(x) if v == h], hand[h]))
            r["attacker_ranks"], r["attacker_hw"] = " ".join(map(str, pick)), " ".join(x[k] for k in pick)
    return rows


def make_attack_plan(town_of, seed=42, hw_seed=HW_SEED):
    """{scenario_id: kasaba} -> plan satirlari. Her kasabada siniflar, sinif icinde (alt tur, oran) esit; esit bolunmuyorsa hata."""
    by_town = defaultdict(list)
    for s in sorted(town_of):
        by_town[town_of[s]].append(s)
    rows = []
    for town in sorted(by_town):
        sids = by_town[town]
        random.Random(f"{seed}:plan:{town}").shuffle(sids)
        per, rest = divmod(len(sids), len(CLASSES))
        if rest or any(per % len(_cells(c)) for c in CLASSES):
            raise ValueError(f"{town}: {len(sids)} sahne {len(CLASSES)} sinif, {len(RATIOS)} oran ve alt turlere tam bolunmuyor")
        for i, (cls, cells) in enumerate((c, _cells(c)) for c in CLASSES):
            for j, s in enumerate(sids[i * per:(i + 1) * per]):
                a, r = cells[j % len(cells)]
                rows.append({"scenario_id": s, "town": town, "attack_class": cls, "attack_type": a, "attacker_ratio": r})
    return choose_attackers(sorted(rows, key=lambda r: r["scenario_id"]), seed, hw_seed)


def strata_of(rows):
    """Bolme katmani: (sinif, oran, alt tur, kasaba). Ilk alanlar daha kati dengelenir (bkz. nested_split)."""
    return {r["scenario_id"]: (r.get("attack_class") or CLASS_OF.get(r["attack_type"], r["attack_type"]),
                               float(r["attacker_ratio"]), r["attack_type"], r.get("town", "")) for r in rows}


def _nested_order(strata, rng):
    """Katman agacini her dalda rastgele sirayla gezer: her katman (ve her ust katman) ardisik bir bloktur."""
    def walk(sids, d):
        if d == len(strata[sids[0]]):
            return [sids[i] for i in rng.permutation(len(sids))]
        g = defaultdict(list)
        for s in sids:
            g[strata[s][d]].append(s)
        keys = sorted(g)
        return [s for i in rng.permutation(len(keys)) for s in walk(g[keys[i]], d + 1)]
    return walk(sorted(strata), 0)


def nested_split(strata, train_frac=0.70, val_frac=0.15, seed=42):
    """Katmanli senaryo bolmesi -> (train, val, test) kumeleri. Birikimli yuvarlama: her katmanda ve her ust katmanda (sinif,
    sinif x oran, ...) val ve test sayisi hedeften 1'den az sapar; toplamlar da oyle."""
    import numpy as np
    if not strata:
        raise ValueError("senaryo yok")
    if len({len(v) for v in strata.values()}) != 1:
        raise ValueError("katman anahtarlari ayni uzunlukta olmali")
    order = _nested_order(strata, np.random.RandomState(seed))
    test_frac = 1.0 - train_frac - val_frac
    out, n_val, n_hold = ([], [], []), 0, 0
    for i, s in enumerate(order, 1):
        # ayrilan (val + test) ve val ayri ayri birikimli yuvarlanir; ayni senaryo ikisine birden dusemez
        if int((val_frac + test_frac) * i + 0.5) > n_hold:
            n_hold += 1
            to_val = int(val_frac / (val_frac + test_frac) * n_hold + 0.5) > n_val
            n_val += to_val
            out[1 if to_val else 2].append(s)
        else:
            out[0].append(s)
    return tuple(set(x) for x in out)


def assign_conditions(rows, seed):
    """Karisik egitim: her train/val senaryosuna TEK kosul -> [{scenario_id, split, condition}]. Test satirinda kosul bos: test her
    kosulda ayri yapilir. (bolme, sinif, kasaba) hucresinde kosul sayilari en cok 1 farkeder; hucre icinde oran ve alt tur sirali."""
    strata = strata_of(rows)
    out = []
    for name, sids in zip(("train", "val", "test"), nested_split(strata, seed=seed)):
        if name == "test":
            out += [{"scenario_id": s, "split": name, "condition": ""} for s in sids]
            continue
        rng = random.Random(f"{seed}:kosul:{name}")
        cells = defaultdict(list)
        for s in sorted(sids):
            c, r, a, town = strata[s]
            cells[(c, town)].append((r, a, rng.random(), s))
        k = 0                                                         # sayac hucreler arasinda surer: toplamlar da dengeli
        for c in rng.sample(sorted({x[0] for x in cells}), len({x[0] for x in cells})):
            towns = sorted(t for cc, t in cells if cc == c)
            for t in rng.sample(towns, len(towns)):
                for *_, s in sorted(cells[(c, t)]):
                    out.append({"scenario_id": s, "split": name, "condition": CONDITIONS[k % len(CONDITIONS)]})
                    k += 1
    return sorted(out, key=lambda r: r["scenario_id"])


def categorical_auc(y, cat):
    """Kategorik alanin tek basina ayirma gucu: kategoriler orneklem ici saldiri payiyla puanlanir (ust sinir, >= 0.5)."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        raise ValueError("tek sinif: AUC tanimsiz")
    d = pd.DataFrame({"y": y, "c": list(cat)})
    return float(roc_auc_score(y, d.groupby("c")["y"].transform("mean")))


def condition_gate(rows, assignment, limit=GATE_AUC):
    """Kosul etiketi saldiriyi ele veriyor mu: bolme basina tum saldirilar ve sinif basina (benign'e karsi) senaryo duzeyi AUC.
    Dondurur [(bolme, sinif, AUC, sinirin altinda mi)]. Senaryo duzeyi yalniz ATAMAYI denetler; mesaj duzeyi leak_audit_v3'te."""
    cls = {r["scenario_id"]: strata_of([r])[r["scenario_id"]][0] for r in rows}
    out = []
    for sp in ("train", "val"):
        a = [(cls[r["scenario_id"]], r["condition"]) for r in assignment if r["split"] == sp]
        for c in ["*"] + sorted({x for x, _ in a} - {BENIGN}):
            b = [(x != BENIGN, k) for x, k in a if c == "*" or x in (c, BENIGN)]
            auc = categorical_auc(*zip(*b))
            out.append((sp, c, round(auc, 4), auc <= limit))
    return out


def hardware_gate(rows, assignment, hw_seed=HW_SEED, limit=GATE_AUC):
    """Donanim turu saldirgani ele veriyor mu: bolme basina, saldirili sahnelerin cekirdek araclarinda saldirgan/durust AUC ('*' ve sinif)."""
    by, d = {r["scenario_id"]: r for r in rows}, defaultdict(list)
    for a in assignment:
        r = by[a["scenario_id"]]
        c = strata_of([r])[r["scenario_id"]][0]
        if c == BENIGN:
            continue
        att = {int(x) for x in r["attacker_ranks"].split()}
        for k, h in enumerate(core_hardware(r["scenario_id"], hw_seed)):
            for key in ("*", c):
                d[(a["split"], key)].append((k in att, h))
    out = []
    for (sp, c), v in sorted(d.items()):
        auc = categorical_auc(*zip(*v))
        out.append((sp, c, round(auc, 4), auc <= limit))
    return out


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def write_csv(p, rows, fields):
    tmp = Path(str(p) + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attacks")
    a.add_argument("--scenes", type=Path, required=True)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--hw-seed", type=int, default=HW_SEED, help="sensor_model.py build --seed ile AYNI olmali")
    c = sub.add_parser("conditions")
    c.add_argument("--hw-seed", type=int, default=HW_SEED)
    c.add_argument("--plan", type=Path, required=True)
    c.add_argument("--seed", type=int, required=True, help="bolme tohumu (42-46)")
    for q in (a, c):
        q.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.cmd == "attacks":
        rows = make_attack_plan({r["scenario_id"]: r["town"] for r in read_csv(a.scenes)}, a.seed, a.hw_seed)
        write_csv(a.out, rows, FIELDS)
        print(f"{len(rows)} sahne, {len(CLASSES)} sinif -> {a.out}")
        return
    rows = read_csv(a.plan)
    asg = assign_conditions(rows, a.seed)
    gate = condition_gate(rows, asg)
    for sp, cls, auc, ok in gate:
        print(f"{sp:5s} {cls:26s} AUC {auc:.3f}{'' if ok else '  > ' + str(GATE_AUC)}")
    hw = hardware_gate(rows, asg, a.hw_seed)
    for sp, cls, auc, ok in hw:
        print(f"{sp:5s} {cls:26s} donanim AUC {auc:.3f}{'' if ok else '  > ' + str(GATE_AUC) + (' (kucuk orneklem, yalniz bilgi)' if cls != '*' else '')}")
    if not all(g[3] for g in hw if g[1] == "*"):                      # sinif basina val/test ~11 sahne: oran gurultusu, kapi yalniz toplamda
        sys.exit("DUR: donanim turu saldirgani ele veriyor; dosya yazilmadi")
    if not all(g[3] for g in gate):
        sys.exit("DUR: kosul etiketi saldiriyi ele veriyor; dosya yazilmadi")
    write_csv(a.out, asg, ["scenario_id", "split", "condition"])


if __name__ == "__main__":
    main()
