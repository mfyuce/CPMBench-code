#!/usr/bin/env bash
# Y14 ek kademe: makalede olup r1_yeniden.sh'in URETMEDIGI sayilar (cpmbench_ppr/review_tiv_r1/y14_eski_sayilar.md). r1_yeniden.sh KADEME=1 ve 2 bittikten sonra;
# 3 ile yan yana kosacaksa LPJ'yi dusur. Yapilandirmalar eski E10 denemeleri (graf_kontrol2.sh ile ayni), YENIDEN AYAR YOK. YALNIZ CPU.
#   systemd-run --user --unit=cpm-r1-ek --collect -p WorkingDirectory=<kod> scripts/r1_ek.sh <e10> <yeni_dizin>
#   GRAF=0: yalniz kisa adimlar (30 LP egitimi yok)
set -eo pipefail
E10=$1; ROOT=$2; D="$ROOT/veri"; OUT="$ROOT/sonuc"; G4="$OUT/graf_v4"
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; LPJ="${LPJ:-16}"; REPO="$(pwd)"
export CUDA_VISIBLE_DEVICES="" PY OUT
for f in logs/veri.ok logs/prep_v4.ok logs/graf_tablo.ok; do [ -f "$OUT/$f" ] || { echo "HATA: once kademe 1 ve 2 ($OUT/$f yok)"; exit 1; }; done
git diff --quiet HEAD -- scripts || { echo "HATA scripts/ degismis"; exit 1; }
exec 8> "$ROOT/kilit_ek"; flock -n 8 || { echo "HATA: zaten suruyor"; exit 1; }
mkdir -p "$G4" "$OUT/logs/is"; git rev-parse HEAD > "$OUT/kod_sha_ek.txt"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }
  touch "$OUT/logs/$n.ok"
}
is() {
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f is
# kisa adimlar: eslestirme kalitesi (ilk 100 senaryo, oracle yalniz olcum), graf dereceleri (120 senaryo), v4 T2 akisi UPER
step eslesme $PY -I scripts/e2_match_probe.py "$REPO" 100 "$D/v3_r1"
for v in v3 v4; do step "derece_$v" $PY scripts/graf_denetim.py --dataset "$D/${v}_r1" --n 120 --workers "$W" --out "$OUT/graf_denetimi/$v"; done
step uper_v4 bash -c "s=\$($PY -c \"import pandas as pd; m=pd.read_csv('$D/v4_r1/manifest.csv'); print(m[m.attack_type=='position_falsification'].scenario_id.iloc[0])\"); echo \"== \$s\"; $PY scripts/asn1_cpm.py --check \"$D/v4_r1/\$s.jsonl\""
tablo() {  # tablo <kok> <veri> <ad>: kol x saldiri F1 ve eslesmis farklar (graf_saldiri_f1.table)
  $PY - "$1" "$2" "$OUT/graf_saldiri" "$3" <<'P'
import sys; sys.path.insert(0, "scripts")
from itertools import combinations
from pathlib import Path
import pandas as pd
import graf_saldiri_f1 as G
kok, veri, out, ad = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out.mkdir(parents=True, exist_ok=True)
kollar = {d.name: {s: pd.read_csv(d / f"s{s}.test.csv.gz")[G.KEY + ["y_true", "y_pred"]] for s in G.SEEDS}
          for d in sorted(x for x in kok.iterdir() if x.is_dir())}
print(G.table(kollar, veri, {}, ad, out, list(combinations(kollar, 2))).round(3).to_string())
P
}
step saldiri_v3 tablo "$OUT/graf" "$D/v3_r1" graf_kontrol
[ "${GRAF:-1}" = 1 ] || { log "EK (kisa) BITTI"; exit 0; }
export CPM_GNN_WINDOW=all CPM_SEARCH_SPACE=e10
Q="$OUT/logs/q_ek.txt"; : > "$Q"
for s in 42 43 44 45 46; do for c in "" _nocons; do
  dc=""; [ -z "$c" ] || dc="--drop-cons"
  while IFS='|' read -r n x; do
    echo "is e10g_$n${c}_s$s $PY scripts/graf_kontrol.py --dataset $D/v4_r1 --seed $s --out $G4 --tune-out $E10 --name e10g_$n$c --family lp --threads 4 $x $dc" >> "$Q"
  done <<< $'exp|--trial 20\nperc|--trial 15\nnoedges|--trial 15 --variant no_edges'
done; done
log "ek: $(wc -l < "$Q") LP"
xargs -a "$Q" -d '\n' -P "$LPJ" -I{} bash -c '{}' || { log "HATA ek egitim eksik; ayni komut kalanlari kosar"; exit 1; }
step saldiri_v4 tablo "$G4" "$D/v4_r1" g2
log "EK BITTI"
