#!/usr/bin/env bash
# R1 ek deneyleri (docs/R1_fren_uyum.md, on kayitli): 2 fren sonucu + 3 uyum saglayan saldirgan. genelleme5.sh ile ayni protokol:
# E9 uzlasi yapilandirmasi, yeniden ayar YOK, e8 yolu, tohum 42-46 senaryo bolmesi, esik o kosunun val'inde. Aileler lp, lgbm_nbr.
#   (a) e8 v3_r1 uzerinde, birim tahmin dokumu (deney 2 icin)          -> <yeni>/sonuc/fren/s<tohum>/
#   (b) e8 v3_r1'de egitim/val/esik, test bolmesi uyarlanmis veriden   -> <yeni>/sonuc/uyum/s<tohum>/ (+ ayni modelle eski test *_eski)
# Veri adimlari (biten atlanir): temiz akis geri kurulur ve kanitlanir (temiz_geri.py: yeniden enjeksiyon 504/504 bayt bayt, durust kayit
# denetimi, truth denetimi), A2 siniri (mk_uyum.py p95), uyarlanmis veri (mk_uyum.py uret), sizinti durma olcutu (mk_uyum.py sizinti; asarsa
# (b) KOSMAZ, deney 3 durur). Sonda deney 2'nin senaryo basina ham sayimlari (fren_sonuc.py); ozet tablo sonraki adim. Yalniz CPU.
#   setsid nohup scripts/fren_uyum5.sh <v3_r1> <temiz_kok> <e9> <yeni_dizin> &       # bitis isareti <yeni>/sonuc/BITTI (hata: HATA)
set -eo pipefail
V3=$1; TZ=$2; E9=$3; OUT=$4/sonuc; D=$4/veri
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; J="${J:-20}"; W="${W:-60}"; CACHE="${CACHE:-$4/cache}"
export CUDA_VISIBLE_DEVICES="" PY OUT CACHE
mkdir -p "$OUT/logs/is" "$D" "$CACHE"
rm -f "$OUT/BITTI" "$OUT/HATA"
trap '[ -f "$OUT/BITTI" ] || touch "$OUT/HATA"' EXIT
git rev-parse HEAD > "$OUT/kod_sha.txt"; git diff --quiet HEAD -- scripts || { echo "HATA scripts/ degismis" | tee -a "$OUT/logs/hat.log"; exit 1; }
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n (rc $?)"; return 1; }
  touch "$OUT/logs/$n.ok"
}
is() {
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  echo "[$(date '+%F %T')] basla $n" >> "$OUT/logs/isler.log"
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; echo "[$(date '+%F %T')] bitti $n" >> "$OUT/logs/isler.log"
  else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f is
UY="$D/v3_uyum"; TV="$TZ/../temiz_v3"
# ── veri ve durma olcutleri ──────────────────────────────────────────────────
[ -d "$TZ/truth" ] || { log "HATA $TZ/truth yok"; exit 1; }
step temiz_geri $PY -I scripts/temiz_geri.py --v3 "$V3" --out "$TZ/clean" --workers "$W"
step temiz_dogrula $PY -I scripts/temiz_geri.py --v3 "$V3" --out "$TZ/clean" --workers "$W" --dogrula          # durma olcutu 2
step temiz_yayin bash -c "rm -rf '$TV' && $PY -I scripts/temiz_geri.py --v3 '$V3' --out '$TZ/clean' --workers $W --yayin '$TV'"
step temiz_truth $PY -I scripts/truth_denetim.py "$TV" "$TZ/truth" "$W"
step a2_p95 $PY -I scripts/mk_uyum.py p95 --v3 "$V3" --out "$D/uyum_p95.json" --workers "$W"
step uyum_uret bash -c "rm -rf '$UY' && $PY -I scripts/mk_uyum.py uret --v3 '$V3' --clean '$TZ/clean' --p95 '$D/uyum_p95.json' --dst '$UY' --workers $W"
step leak_v3 $PY -I scripts/leak_audit_v3.py --v3 "$V3" --n 504 --out "$OUT/leak_v3_r1.csv"
step leak_uyum $PY -I scripts/leak_audit_v3.py --v3 "$UY" --n 504 --out "$OUT/leak_uyum.csv"
DENEY3=1
if [ ! -f "$OUT/logs/sizinti.ok" ]; then
  set +e; $PY -I scripts/mk_uyum.py sizinti --eski "$OUT/leak_v3_r1.csv" --yeni "$OUT/leak_uyum.csv" --out "$OUT/sizinti_karsi.csv" \
    > "$OUT/logs/sizinti.log" 2>&1; rc=$?; set -e
  case $rc in 0) touch "$OUT/logs/sizinti.ok";; 2) DENEY3=0; log "DENEY 3 DURDU: sizinti durma olcutu (logs/sizinti.log)";; *) log "HATA sizinti"; exit 1;; esac
fi
# ── onbellekler (ozellik, LP grafi, komsuluk) ────────────────────────────────
prep() {  # prep <ad> <veri>
  $PY -c "
import sys; sys.path.insert(0, 'scripts')
from pathlib import Path
import e9_tune as E, train_eval as te
from feature_extractor import load_dataset, FEATURE_COLS
from nbr_features import nbr_table, NBR_GRAPHS
E._setup(4); c = Path('$CACHE'); d = Path('$2'); te._EXTRACT_WORKERS['n'] = $W
sids = sorted(load_dataset(d, cache_dir=c, workers=$W)['scenario_id'].unique())
for mode, prox in set(NBR_GRAPHS.values()) | {E.GRAPHS[E.sample_configs('lp')[E.consensus_trial('$E9', 'lp')[0]]['graph']]}:
    te.load_gnn_sequences(d, sids, FEATURE_COLS, edge_mode=mode, proximity_threshold_m=prox, cache_dir=c); print(mode, prox, flush=True)
nbr_table(d, c, workers=$W); print('hazir', len(sids))"
}
step prep_v3 prep v3 "$V3"
[ "$DENEY3" = 0 ] || step prep_uyum prep uyum "$UY"
# ── egitim ───────────────────────────────────────────────────────────────────
Q="$OUT/logs/q.txt"; : > "$Q"
for f in lp lgbm_nbr; do for s in 42 43 44 45 46; do                          # LP once (en uzun)
  th=4; [ $f = lp ] || th=8
  echo "is fren_s${s}_$f $PY scripts/e9_tune.py e8 --dataset $V3 --out $OUT/fren --tune-out $E9 --family $f --name s$s --seed $s --threads $th --cache-dir $CACHE" >> "$Q"
  [ "$DENEY3" = 0 ] || echo "is uyum_s${s}_$f $PY scripts/e9_tune.py e8 --dataset $V3 --test-dataset $UY --out $OUT/uyum --tune-out $E9 --family $f --name s$s --seed $s --threads $th --cache-dir $CACHE" >> "$Q"
done; done
log "egitim basla: $(wc -l < "$Q") is (deney 3: $DENEY3)"
xargs -a "$Q" -d '\n' -P "$J" -I{} bash -c '{}' || { log "HATA eksik is (hat.log); ayni komut kalanlari kosar"; exit 1; }
# ── deney 2 ham sayimlar (senaryo basina; ozet tablo sonraki adim) ──────────
step fren_sayim $PY -I scripts/fren_sonuc.py --temiz "$TV" --v3 "$V3" --truth "$TZ/truth" --bilinmeyen "$TZ/bilinmeyen.json" \
  --pred "$OUT"/fren/s4?/pred_units_*.csv.gz --out "$OUT/fren_sonuc.csv" --workers "$W"
log "FREN-UYUM BITTI (deney 3: $DENEY3)"
touch "$OUT/BITTI"
