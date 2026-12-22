"""
Y13 kademe 2, GPU parcasi: varsayilan ayarli EvolveGCN-O, TGN ve EvolveGCN-H-Improved, dis makinede (train_eval.py ile ayni egitim islevi).
  paket  (veri makinesi): graf dizilerini ve bes bolmeyi tek dosyaya yazar + gereken kodu kopyalar. Ham kayit, yol, parola girmez.
  kos    (GPU makinesi) : biten (model, tohum) atlanir; her epoch sonunda ara kayit; --saat dolarken durur, ayni komut
                           kaldigi epoch'tan surer (cikti dizini tasinir). CPU'da da calisir. --epok-dene N: yalniz sure olcumu.
  bak    : sonuc ozeti.   topla: biten sonuclar + gunlukler + kod sha + sha256 listesi tek tar (ara kayit girmez).

  python scripts/evren_gnn.py paket --dataset N/v3_t4fix --out PAKET
  python evren_gnn.py kos --veri veri.pt --out cikti --saat 3.5 [--model tgn --tohum 42]
"""
import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
KOD = ["evren_gnn.py", "train_eval.py", "gnn_models.py", "eval_unit.py", "matching.py", "feature_extractor.py", "plausibility.py",
       "world_frame.py", "annotations.py"]
MODELLER = ["evolvegcn_hi", "tgn", "evolvegcn_o"]
ADLAR = {"evolvegcn_hi": "EvolveGCN-H-Improved", "tgn": "TGN", "evolvegcn_o": "EvolveGCNO"}
TOHUMLAR = [42, 43, 44, 45, 46]


def _sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def topla(a):
    shutil.copy(Path(__file__).resolve().parent / "kod_sha.txt", a.out / "kod_sha.txt")
    fs = sorted(f for f in a.out.iterdir() if f.name.endswith((".json", ".log") + ((".pred.csv.gz",) if a.tahmin else ())) or f.name == "kod_sha.txt")
    (a.out / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.name}\n" for f in fs))
    with tarfile.open(a.tar, "w:gz") as t:
        for f in fs + [a.out / "SHA256SUMS"]:
            t.add(f, arcname=f"evren_gnn/{f.name}")
    print(f"{a.tar}: {len(fs)} dosya, {a.tar.stat().st_size / 1e6:.1f} MB, sha256 {_sha(a.tar)}")


def paket(a):
    import torch
    import e9_tune as T
    import train_eval as te
    from feature_extractor import FEATURE_COLS
    T._setup(8)
    cache = Path(a.cache_dir) if a.cache_dir else Path.home() / ".cache" / "cpmbench"
    te._EXTRACT_WORKERS["n"] = a.workers
    bol = {s: [d["scenario_id"].unique().tolist() for d in T.load_split(a.dataset, s, cache)] for s in TOHUMLAR}
    sids = sorted({x for v in bol[TOHUMLAR[0]] for x in v})
    seqs = {}
    for q in te.load_gnn_sequences(Path(a.dataset), sids, FEATURE_COLS, edge_mode="perception", proximity_threshold_m=100.0, cache_dir=cache):
        q = dict(q, snapshots=[s.to_dict() for s in q["snapshots"]])
        seqs[q["scenario_id"]] = q
    assert sorted(seqs) == sids, "graf dizisi eksik"
    a.out.mkdir(parents=True)
    torch.save({"seqs": seqs, "bolme": bol, "features": list(FEATURE_COLS)}, a.out / "veri.pt")
    for k in KOD:
        shutil.copy(Path(__file__).resolve().parent / k, a.out / k)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=Path(__file__).parent).stdout.strip()
    (a.out / "kod_sha.txt").write_text(sha + "\n")
    (a.out / "SHA256SUMS").write_text("".join(f"{_sha(f)}  {f.name}\n" for f in sorted(a.out.iterdir()) if f.name != "SHA256SUMS"))
    torch.load(a.out / "veri.pt", weights_only=True)            # dis makinede guvenli kipte aciliyor mu
    for f in sorted(a.out.iterdir()):
        print(f"{f.stat().st_size/1e6:9.1f} MB  {f.name}")


def _veri(girdi, sha, gecici):
    """veri.pt'yi adina degil sha256'sina gore bulur: dosya, klasor ya da icinde tar olabilir."""
    ad = [girdi] if girdi.is_file() else sorted(f for f in girdi.rglob("*") if f.is_file())
    if sha is None:
        assert len(ad) == 1, "--sha verilmedi, tek dosya bekleniyor"
        return ad[0]
    for f in ad:
        if _sha(f) == sha:
            return f
    for f in ad:
        if not tarfile.is_tarfile(f):
            continue
        with tarfile.open(f) as t:                              # yalniz duz dosyalar, sabit ada yazilir (arsivdeki yol kullanilmaz)
            for m in t:
                if m.isfile():
                    gecici.mkdir(parents=True, exist_ok=True)
                    with t.extractfile(m) as s, open(gecici / "veri.pt", "wb") as o:
                        shutil.copyfileobj(s, o)
                    if _sha(gecici / "veri.pt") == sha:
                        return gecici / "veri.pt"
    sys.exit("HATA: sha256'si uyan veri dosyasi yok")


def _seqs(d, sids):
    from torch_geometric.data import Data
    return [dict(d["seqs"][s], snapshots=[Data(**x) for x in ({k: (v.clone() if hasattr(v, "clone") else v) for k, v in y.items()}
                                                             for y in d["seqs"][s]["snapshots"])]) for s in sids]


def kos(a):
    import numpy as np
    import pandas as pd
    import torch
    import torch_geometric
    import train_eval as te
    from feature_extractor import set_feature_set
    from world_frame import set_matching
    set_matching("deployable", 4.0)
    set_feature_set("plaus")
    te._UNIT["mode"] = "window"
    torch.set_num_threads(a.threads)
    son = time.time() + a.saat * 3600
    a.out.mkdir(parents=True, exist_ok=True)
    d = torch.load(_veri(a.veri, a.sha, a.out / "girdi"), weights_only=True)
    for m in a.model:
        for s in a.tohum:
            base = a.out / f"{m}_s{s}"
            if base.with_suffix(".json").exists():
                continue
            if time.time() > son:
                print(f"sure doldu, baslatilmadi: {m} s{s}", flush=True)
                continue
            t0 = time.time()
            tr, va, ts = (_seqs(d, x) for x in d["bolme"][s])
            st = te.normalize_gnn_sequences(tr)
            te.normalize_gnn_sequences(va, stats=st)
            te.normalize_gnn_sequences(ts, stats=st)
            cls, kw = {"evolvegcn_o": (te.EvolveGCNModel, {"hidden": 64}), "tgn": (te.TGNModel, {"memory_dim": 64, "hidden": 64}),
                       "evolvegcn_hi": (te.EvolveGCNHImprovedModel, {"num_of_nodes": int(np.median([q["num_nodes"] for q in tr])),
                                                                    "recurrent_dim": 16})}[m]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            # train_eval.py varsayilanlari (r1_seeds_t3fix.sh: --gnn-val-ckpt true)
            ck = a.out / f"{m}_s{s}.ckpt"
            onceki = json.loads(ck.with_suffix(".sure").read_text()) if ck.with_suffix(".sure").exists() else 0.0
            try:
                met, pa, _ = te.train_eval_gnn(cls, kw, tr, ts, {}, a.epok_dene or a.epok, s, val_seqs=va,
                                               train_kwargs={"lr": 1e-3, "patience": 10, "loss_mode": "auto", "loss_fn": "ce", "class_weight": True,
                                                             "ckpt": None if a.epok_dene else ck, "stop_at": son})
            except TimeoutError as e:
                ck.with_suffix(".sure").write_text(json.dumps(onceki + time.time() - t0))
                print(f"{m} s{s}: {e}", flush=True)
                continue
            if a.epok_dene:
                gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0
                print(f"DENEME {m} s{s}: {a.epok_dene} epoch, yukleme+egitim+test {time.time()-t0:.0f} s, {gb:.1f} GB (sonuc yazilmadi)", flush=True)
                continue
            L = te._LAST
            u = L["keys"].copy()
            u["y_true"], u["y_pred"], u["p_attack"] = L["y_true"], L["y_pred"], L["y_prob"]
            u.to_csv(a.out / f"{m}_s{s}.pred.csv.gz", index=False)
            r = {"model": m, "ad": ADLAR[m], "seed": s, **met, **{f"F1_{k}": v for k, v in pa.items()}, "secs": round(onceki + time.time() - t0, 1),
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "torch": torch.__version__,
                 "pyg": torch_geometric.__version__, "python": platform.python_version(),
                 "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if torch.cuda.is_available() else 0}
            tmp = base.with_suffix(".tmp")
            tmp.write_text(json.dumps(r, indent=1, default=float))
            tmp.rename(base.with_suffix(".json"))
            for x in (ck, ck.with_suffix(".sure")):
                x.unlink(missing_ok=True)
            print(f"bitti {m} s{s}: F1 {met['F1']} {r['secs']:.0f} s, {r['gpu_gb']} GB", flush=True)
            del tr, va, ts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    bak(a)


def bak(a):
    import pandas as pd
    r = [json.loads(p.read_text()) for p in sorted(a.out.glob("*.json"))]
    if r:
        t = pd.DataFrame(r)
        print(t[["model", "seed", "F1", "AUC", "secs", "gpu_gb", "gpu"]].to_string(index=False))
        print(t.groupby("model")["F1"].agg(["count", "mean", "std"]).round(4))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    c = p.add_subparsers(dest="komut", required=True)
    q = c.add_parser("paket")
    q.add_argument("--dataset", required=True)
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--workers", type=int, default=16)
    q.add_argument("--cache-dir")
    q = c.add_parser("kos")
    q.add_argument("--veri", required=True, type=Path, help="veri.pt, onu iceren klasor ya da tar")
    q.add_argument("--sha", help="veri.pt'nin sha256'si (SHA256SUMS)")
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--saat", type=float, default=3.5)
    q.add_argument("--model", nargs="+", default=MODELLER, choices=MODELLER)
    q.add_argument("--tohum", nargs="+", type=int, default=TOHUMLAR)
    q.add_argument("--epok", type=int, default=40)
    q.add_argument("--epok-dene", type=int, help="yalniz sure/bellek olcumu: bu kadar epoch, sonuc ve ara kayit yok")
    q.add_argument("--threads", type=int, default=8)
    q = c.add_parser("bak")
    q.add_argument("--out", required=True, type=Path)
    q = c.add_parser("topla")
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--tar", required=True, type=Path)
    q.add_argument("--tahmin", action="store_true", help="birim tahminlerini de ekle (GPU sunucusu; Evren'den YALNIZ metrik ve gunluk cikar)")
    a = p.parse_args(argv)
    {"paket": paket, "kos": kos, "bak": bak, "topla": topla}[a.komut](a)


if __name__ == "__main__":
    main()
