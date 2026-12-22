"""D2 tablo onbellegi: e9_tune prep'in load_dataset'i workers=1 ile okuyor (dosya basina ~6 dk). Burada dosya basina ozellikler paralel
cikarilir (feature_extractor._rows_for_file, ayni MATCHING ayari: e9_tune._setup), sonra her veri dizini icin load_dataset ile ayni
bicimde birlestirilip ayni anahtarla onbellege yazilir (sonraki load_dataset 'cache HIT'). Kod: 5ba5b06 worktree."""
import sys, os, time, pickle, hashlib
from pathlib import Path
SC = Path.home() / "cpmbench_s5_5ba5b06" / "scripts"
sys.path.insert(0, str(SC))
import e9_tune
e9_tune._setup(1)
import feature_extractor as fe
import pandas as pd
import multiprocessing as mp
F = Path.home() / "cpmbench_s5_full"; D = F / "D2"; ROWS = F / "egitim_D2" / "rows"; ROWS.mkdir(parents=True, exist_ok=True)
CACHE = Path.home() / ".cache" / "cpmbench"
NW = int(os.environ.get("NW", "90"))
conds = ["day", "night", "rain", "fog"]
dirs = [D / c / "MIX/n38/ldm" for c in conds] + [D / "mix" / f"s{s}" / "MIX/n38/ldm" for s in (42, 43, 44, 45, 46)]

def rp(f): return ROWS / (hashlib.sha1(str(f.resolve()).encode()).hexdigest()[:20] + ".pkl")

def work(f):
    p = rp(f)
    if p.exists(): return str(p)
    rows = fe._rows_for_file(f)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "wb") as fp: pickle.dump(rows, fp, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(p); return str(p)

if __name__ == "__main__":
    files = sorted({f.resolve() for d in dirs[:4] for f in fe.scenario_files(d)})
    print(len(files), "dosya", flush=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(NW) as pool:
        for i, _ in enumerate(pool.imap_unordered(work, files, chunksize=1)):
            if i % 50 == 0: print(i, f"{time.time()-t0:.0f}s", flush=True)
    print("cikarim bitti", flush=True)
    for d in dirs:
        key = fe._dataset_cache_key(d, None); cp = CACHE / f"dataset_{key}.pkl"
        if cp.exists(): print("var", d, flush=True); continue
        rows = []
        for f in fe.scenario_files(d):
            with open(rp(f), "rb") as fp: rows.extend(pickle.load(fp))
        df = pd.DataFrame(rows); tmp = cp.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as fp: pickle.dump(df, fp, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(cp); print("yazildi", d, len(df), cp.name, flush=True)
    print("TABLO bitti", flush=True)
