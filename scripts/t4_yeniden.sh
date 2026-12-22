#!/usr/bin/env bash
# Y13: T4 (replay) bosluk duzeltmesinden sonra makaledeki sonuclarin yeniden kosusu (docs/T4_bosluk.md). Yapilandirmalar E9/E10 secimi,
# YENIDEN AYAR YOK. YALNIZ CPU. Biten adim/is atlanir; ayni komutla kaldigi yerden surer. Asagidaki ilk dort dizin YALNIZ OKUNUR.
#   systemd-run --user --unit=cpm-t4 --collect -p WorkingDirectory=<kod> scripts/t4_yeniden.sh <e1_v3> <e9> <e10> <e11_real> <yeni_dizin>
#   <e9>, <e10>: secim.json olan dizinler (e9'da denemeler.csv de). Kademe: KADEME=veri | 1 | 2 | 3 | hepsi (varsayilan hepsi)
#   2 ve 3, kademe 1'den sonra YAN YANA kosabilir (ayri birim; toplam is parcacigi LPJ x 4 + GBJ x 16 <= cekirdek olsun)
#   veri: surumler + kapilar; 1: ayarli sonuclar; 2: varsayilan tablosal modeller, LP ablasyonu, ana graf kollari (GNN'ler ayri: scripts/evren_gnn.py)
#   3: karisik siddette yeniden ayar (24 deneme x 5 aile x 5 tohum; eski sure 4-5 sa) ve kayipli alici (eski sure ~8,5 sa)
set -eo pipefail
E1=$1; E9=$2; E10=$3; K=$4; ROOT=$5; KAD=${KADEME:-hepsi}; D="$ROOT/veri"; OUT="$ROOT/sonuc"
for x in "$E1" "$E9" "$E10" "$K"; do
  case "$(realpath -m "$ROOT")/" in "$(realpath "$x")"/*) echo "HATA: yeni dizin $x altinda olamaz"; exit 1;; esac
done
for f in "$E9/secim.json" "$E9/denemeler.csv" "$E10/secim.json" "$E1/scenarios.csv" "$K/veri/v3_f1/manifest.csv" "$K/veri/v3_f2/manifest.csv"; do
  [ -f "$f" ] || { echo "HATA: yok $f"; exit 1; }
done
PY="${PY:-$HOME/miniconda3/envs/cpmbench/bin/python}"; W="${W:-32}"; LPJ="${LPJ:-16}"; GBJ="${GBJ:-3}"; PRJ="${PRJ:-2}"
export CUDA_VISIBLE_DEVICES="" PY E9 E10 OUT
mkdir -p "$D" "$OUT/logs/is"
exec 8> "$ROOT/kilit_kademe_$KAD"; flock -n 8 || { echo "HATA: KADEME=$KAD bu dizinde zaten suruyor"; exit 1; }
exec 9> "$ROOT/kilit_veriadimi"; flock 9                                                 # kademeler yan yana: veri adimlari tek elden
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/logs/hat.log"; }
step() {
  local n=$1; shift
  [ -f "$OUT/logs/$n.ok" ] && return 0
  log "$n"; "$@" > "$OUT/logs/$n.log" 2>&1 || { log "HATA $n"; return 1; }
  touch "$OUT/logs/$n.ok"
}
[ -f "$OUT/logs/veri.ok" ] || [ "$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-80}" ] || { log "HATA bos alan < ${MIN_GB:-80} GB"; exit 1; }
git rev-parse HEAD > "$OUT/kod_sha.txt"; git diff --quiet HEAD -- scripts || { log "HATA scripts/ degismis"; exit 1; }

# ── veri ─────────────────────────────────────────────────────────────────────
fix() { rm -rf "$3"; $PY scripts/mk_t4fix.py --src "$1" --clean "$2" --dst "$3" --workers "$W"; }
step fix_v3 fix "$E1/v3_t3fix" "$E1/clean" "$D/v3_t4fix"
step fix_v4 fix "$E1/v4" "$E1/clean" "$D/v4_t4fix"
for v in sev05 sev20 duty55 mixed; do step "fix_$v" fix "$E1/v3_${v}_t3fix" "$E1/clean" "$D/v3_${v}_t4fix"; done
for l in 1 2; do step "fix_f$l" fix "$K/veri/v3_f$l" "$K/veri/clean_f$l" "$D/v3_f${l}_t4fix"; done
MAN="$D/v3_t4fix/manifest.csv"
# kapilar: mesaj zamanlamasi ve tek alan
for v in v3 v4; do
  step "zaman_$v" $PY scripts/timing_probe.py --data "$D/${v}_t4fix" --workers "$W" --out "$OUT/timing_$v.csv" --max-auc 0.6
  step "leak_$v" $PY scripts/leak_audit_v3.py --v3 "$D/${v}_t4fix" --n 504 --out "$OUT/leak_audit_$v.csv"
done
step cps $PY scripts/realism_layers.py cps --data-dir "$D/v3_t4fix" --clean-dir "$E1/clean" --out-dir "$D/v3_cps" --workers "$W"
step f1_cps $PY scripts/realism_layers.py cps --data-dir "$D/v3_f1_t4fix" --clean-dir "$K/veri/clean_f1" --out-dir "$D/v3_f1_cps" --workers "$W"
step uper bash -c "
  for s in \$($PY -c \"import pandas as pd; print(*pd.read_csv('$MAN').groupby('attack_type').head(3).scenario_id)\"); do
    for d in '$D/v3_t4fix' '$D/v3_cps/wire'; do echo \"== \$d \$s\"; $PY scripts/asn1_cpm.py --check \"\$d/\$s.jsonl\" || exit 1; done
  done"
touch "$OUT/logs/veri.ok"; log "VERI HAZIR (KADEME=$KAD)"; flock -u 9
[ "$KAD" != veri ] || exit 0

# ── hazirlik (ozellik + graf onbellegi) ve egitim isleri ─────────────────────
declare -A SET=([v3]="$D/v3_t4fix" [v4]="$D/v4_t4fix" [f1]="$D/v3_f1_t4fix" [f2]="$D/v3_f2_t4fix" [cps]="$D/v3_cps/ldm" [f1_cps]="$D/v3_f1_cps/ldm"
                [sev05]="$D/v3_sev05_t4fix" [sev20]="$D/v3_sev20_t4fix" [duty55]="$D/v3_duty55_t4fix" [mixed]="$D/v3_mixed_t4fix")
prep() {  # prep <ad> <veri>: v4 E10 girdisiyle (pencerenin butun tikleri)
  [ -f "$OUT/logs/prep_$1.ok" ] && return 0
  [ "$1" != v4 ] || export CPM_GNN_WINDOW=all CPM_SEARCH_SPACE=e10
  { $PY scripts/e9_tune.py prep --dataset "$2" --workers "$W" &&
    $PY -c "import sys;sys.path.insert(0,'scripts');from pathlib import Path;import e9_tune;e9_tune._setup(8);from nbr_features import nbr_table;nbr_table(Path('$2'),Path.home()/'.cache'/'cpmbench')"; } \
    > "$OUT/logs/prep_$1.log" 2>&1 || { echo "HATA prep $1" >> "$OUT/logs/hat.log"; return 1; }
  touch "$OUT/logs/prep_$1.ok"
}
is() {  # is <ad> <komut...>: tek egitim; biteni atlar, hatayi gunluge yazar
  local n=$1; shift
  [ -f "$OUT/logs/is/$n.ok" ] && return 0
  echo "[$(date '+%F %T')] basla $n" >> "$OUT/logs/isler.log"
  if "$@" > "$OUT/logs/is/$n.log" 2>&1; then touch "$OUT/logs/is/$n.ok"; echo "[$(date '+%F %T')] bitti $n" >> "$OUT/logs/isler.log"
  else echo "[$(date '+%F %T')] HATA $n" >> "$OUT/logs/hat.log"; return 1; fi
}
export -f prep is; export W
havuz() { [ ! -s "$2" ] || xargs -a "$2" -d '\n' -P "$1" -I{} bash -c '{}'; }   # havuz <es zamanli> <komut dosyasi>; hata varsa rc != 0
iki_havuz() {  # LP (4 is parcacigi) ve agac (16) kuyruklari birlikte
  local bad=0; havuz "$LPJ" "$1" & local p=$!
  havuz "$GBJ" "$2" || bad=1
  wait $p || bad=1
  [ "$bad" = 0 ] || { log "HATA egitim eksik (hat.log); ayni komut kalanlari kosar"; return 1; }
}
th() { [ "$1" = lp ] && echo 4 || echo 16; }

if [ "$KAD" = 1 ] || [ "$KAD" = hepsi ]; then
  log "kademe 1 hazirlik"
  Q="$OUT/logs/q_prep.txt"; for n in v3 v4 f1 f2 cps f1_cps sev05 sev20 duty55 mixed; do echo "prep $n ${SET[$n]}"; done > "$Q"
  havuz "$PRJ" "$Q" || { log "HATA hazirlik"; exit 1; }
  QL="$OUT/logs/q1_lp.txt"; QG="$OUT/logs/q1_agac.txt"; : > "$QL"; : > "$QG"
  ekle() { if [ "$1" = lp ]; then echo "$2" >> "$QL"; else echo "$2" >> "$QG"; fi; }
  TUM="lp lgbm xgb lgbm_nbr xgb_nbr"
  for s in 42 43 44 45 46; do for f in $TUM; do                                    # en uzun isler once: v4 LP
    ekle $f "CPM_GNN_WINDOW=all CPM_SEARCH_SPACE=e10 is v4_${f}_s$s $PY scripts/e9_tune.py rerun --dataset ${SET[v4]} --out $OUT/v4 --tune-out $E10 --family $f --seed $s --threads $(th $f)"
  done; done
  for s in 42 43 44 45 46; do for f in $TUM; do
    ekle $f "is v3_${f}_s$s $PY scripts/e9_tune.py rerun --dataset ${SET[v3]} --out $OUT/v3 --tune-out $E9 --family $f --seed $s --threads $(th $f)"
  done; done
  mkdir -p "$OUT/v3"; cp "$E9/secim.json" "$OUT/v3/secim.json"                      # ablate secimi --out dizininden okur
  for s in 42 43 44 45 46; do                                                      # grafsiz ayarli LP (docs/E9_ayar.md: GRU yalniz)
    ekle lp "is v3_grafsiz_s$s $PY scripts/e9_tune.py ablate --dataset ${SET[v3]} --out $OUT/v3 --seed $s --variant gru_only --threads 4"
  done
  for n in cps f1_cps f1 f2; do for s in 42 43 44 45 46; do for f in lp lgbm lgbm_nbr; do
    ekle $f "is ${n}_${f}_s$s $PY scripts/e9_tune.py rerun --dataset ${SET[$n]} --out $OUT/$n --tune-out $E9 --family $f --seed $s --threads $(th $f)"
  done; done; done
  e8() { local n=$1 s=$2 d=$3; shift 3; for f in $TUM; do
    ekle $f "is e8_${n}_$f $PY scripts/e9_tune.py e8 --dataset $d --out $OUT/e8 --tune-out $E9 --family $f --name $n --seed $s --threads $(th $f) $*"; done; }
  for v in sev05 sev20 duty55 mixed; do e8 "v3_$v" 42 "${SET[$v]}"; done
  for s in 43 44; do e8 "v3_sev05_s$s" $s "${SET[sev05]}"; done
  for t in Town04 Town05 Town10HD; do e8 "holdout_town_$t" 42 "${SET[v3]}" --holdout "town=$t" --scenario-meta "$E1/scenarios.csv"; done
  for t in ClearNoon ClearSunset CloudyNoon CloudySunset WetNoon; do e8 "holdout_weather_$t" 42 "${SET[v3]}" --holdout "weather=$t" --scenario-meta "$E1/scenarios.csv"; done
  log "kademe 1 egitim: $(wc -l < "$QL") LP, $(wc -l < "$QG") agac"
  iki_havuz "$QL" "$QG"
  for s in 42 43 44 45 46; do                                                      # e9_sig.py'nin bekledigi ad
    mkdir -p "$OUT/v3/abl_e6/s$s"
    cp "$OUT/v3/ablasyon/s$s"/gru_only_*.test.csv.gz "$OUT/v3/abl_e6/s$s/pred_units_LP-GNN_ayarli_grafsiz.csv.gz"
  done
  for n in v3 v4; do
    step "sig_$n" $PY scripts/e9_sig.py --root "$OUT/$n" --out "$OUT/$n/anlamlilik"
    step "e6_$n" $PY scripts/e6_stats.py --runs "$OUT/$n"/sel/s4? --manifest "$D/${n}_t4fix/manifest.csv" --scenarios "$E1/scenarios.csv" --ref LightGBM_ayarli --out "$OUT/$n/e6"
  done
  for n in v3 v4 f1 f2 cps f1_cps; do step "stats_$n" $PY scripts/k4_attack_stats.py --runs "$OUT/$n"/sel/s4? --manifest "$MAN" --out "$OUT/$n"; done
  step e8_tablo $PY scripts/e9_e8_table.py --root "$OUT/e8" --out "$OUT/e8"
  step alici $PY scripts/e8_receiver.py --v3 "$D/v3_t4fix" --pred "$OUT"/v3/sel/s*/pred_units_{LP-GNN,LightGBM,LightGBM+komsu}_ayarli.csv.gz --out "$OUT/alici.csv"
  step kural $PY scripts/rule_baseline.py --dataset "$D/v3_t4fix" --out "$OUT/kural"
  step sayim $PY scripts/paper_tables_counts.py --out "$OUT/sayim" --manifest "$MAN" --scenarios "$E1/scenarios.csv" --preds "$OUT/v3/sel/s{s}/pred_units_LP-GNN_ayarli.csv.gz"
  log "KADEME 1 BITTI"
fi

if [ "$KAD" = 2 ] || [ "$KAD" = hepsi ]; then
  [ -f "$OUT/logs/prep_v3.ok" ] || { log "HATA once kademe 1 (prep_v3)"; exit 1; }
  V="${SET[v3]}"; S="$OUT/varsayilan"; G="$OUT/graf"; mkdir -p "$S" "$G"
  ORT="--unit window --match-gate 4.0 --gnn-val-ckpt true --extract-workers 16"
  # ilk tohum tek basina: oracle/base onbellekleri paralel islerce yarisarak kurulmasin
  for s in 42; do
    is "oracle_s$s" $PY scripts/train_eval.py --dataset "$V" --output "$S/oracle_plaus_s$s" $ORT --threads 16 --features plaus --matching oracle --skip-gnn --seed $s --gnn-seeds $s
    is "base_s$s" $PY scripts/train_eval.py --dataset "$V" --output "$S/base_deploy_s$s" $ORT --threads 16 --features base --matching deployable --skip-gnn --seed $s --gnn-seeds $s
    is "main_s$s" $PY scripts/train_eval.py --dataset "$V" --output "$S/main_plaus_s$s" $ORT --threads 16 --features plaus --matching deployable --skip-gnn --seed $s --gnn-seeds $s
    is "lpv_full_s$s" $PY scripts/train_eval.py --dataset "$V" --output "$S/lp_full_s$s" $ORT --threads 4 --features plaus --matching deployable --only-model local_preserving --lp-variant full --seed $s --gnn-seeds $s
  done
  QL="$OUT/logs/q2_lp.txt"; QG="$OUT/logs/q2_agac.txt"; : > "$QL"; : > "$QG"
  for s in 42 43 44 45 46; do
    for c in "lp_perc|perception_p100|" "lp_noedges|perception_p100|--variant no_edges" "lp_prox|proximity_only_p100|" "lp_perc_shuf|perception_p100|--shuffle" \
             "lp_perc_nocons|perception_p100|--drop-cons" "lp_prox_nocons|proximity_only_p100|--drop-cons"; do
      IFS='|' read -r n g x <<< "$c"
      echo "is main_${n}_s$s $PY scripts/graf_kontrol.py --dataset $V --seed $s --out $G --tune-out $E9 --name main_$n --family lp --graph $g --threads 4 $x" >> "$QL"
    done
    for v in full gru_only gat_only mean no_edge_attr no_edges; do
      echo "is lpv_${v}_s$s $PY scripts/train_eval.py --dataset $V --output $S/lp_${v}_s$s $ORT --threads 4 --features plaus --matching deployable --only-model local_preserving --lp-variant $v --seed $s --gnn-seeds $s" >> "$QL"
    done
    echo "is oracle_s$s $PY scripts/train_eval.py --dataset $V --output $S/oracle_plaus_s$s $ORT --threads 16 --features plaus --matching oracle --skip-gnn --seed $s --gnn-seeds $s" >> "$QG"
    echo "is base_s$s $PY scripts/train_eval.py --dataset $V --output $S/base_deploy_s$s $ORT --threads 16 --features base --matching deployable --skip-gnn --seed $s --gnn-seeds $s" >> "$QG"
    echo "is main_s$s $PY scripts/train_eval.py --dataset $V --output $S/main_plaus_s$s $ORT --threads 16 --features plaus --matching deployable --skip-gnn --seed $s --gnn-seeds $s" >> "$QG"
  done
  log "kademe 2 egitim: $(wc -l < "$QL") LP, $(wc -l < "$QG") tablosal"
  iki_havuz "$QL" "$QG"
  step varsayilan_tablo $PY scripts/r1_seeds_table.py --root "$S" --out "$OUT/varsayilan_ozet"
  step graf_tablo $PY scripts/graf_kontrol_ozet.py "$G"
  log "KADEME 2 BITTI"
fi

if [ "$KAD" = 3 ] || [ "$KAD" = hepsi ]; then
  [ -f "$OUT/logs/prep_v3.ok" ] || { log "HATA once kademe 1 (prep_v3)"; exit 1; }
  V="${SET[v3]}"; MIX="$D/v3_sevmix"; QL="$OUT/logs/q3_lp.txt"; QG="$OUT/logs/q3_agac.txt"; : > "$QL"; : > "$QG"
  mix() { rm -rf "$MIX"; $PY scripts/mk_sevmix.py --e1 "$D" --out "$MIX" --src v3_sev05_t4fix v3_t4fix v3_sev20_t4fix; }
  step sevmix_veri mix
  prep sevmix "$MIX"
  for c in ideal orta kotu; do step "rx_prep_$c" $PY scripts/e9_rx.py prep --dataset "$V" --channel "$c" --workers "$W"; done
  # karisik siddet: e9_tune isci kuyrugu denemeleri kendi paylasir (K=24); secim yalniz val
  for i in $(seq 1 "$LPJ"); do echo "is mix_lp_w$i $PY scripts/e9_tune.py worker --dataset $MIX --out $OUT/sevmix --families lp --threads 4 --name lp$i" >> "$QL"; done
  for i in $(seq 1 "$GBJ"); do echo "is mix_agac_w$i $PY scripts/e9_tune.py worker --dataset $MIX --out $OUT/sevmix --families lgbm xgb lgbm_nbr xgb_nbr --threads 16 --name g$i" >> "$QG"; done
  for c in ideal orta kotu; do for s in 42 43 44 45 46; do for f in lp lgbm_rxf lgbm_nbr_rxf lgbm_nbr; do
    [ "$f" = lp ] && q="$QL" || q="$QG"
    echo "is rx_${c}_${f}_s$s $PY scripts/e9_rx.py run --dataset $V --tune-out $E9 --out $OUT/rx --channel $c --family $f --seed $s --threads $(th $f)" >> "$q"
  done; done; done
  log "kademe 3 egitim"
  iki_havuz "$QL" "$QG"
  step mix_sec $PY scripts/e9_tune.py select --out "$OUT/sevmix"
  step mix_sig $PY scripts/e9_sig.py --root "$OUT/sevmix" --out "$OUT/sevmix/anlamlilik"
  step mix_siddet $PY scripts/sevmix_tablo.py --root "$OUT/sevmix" --manifest "$MIX/manifest.csv" --out "$OUT/sevmix/siddet.csv"
  step rx_tablo $PY scripts/e9_rx_table.py --root "$OUT/rx" --out "$OUT/rx"
  log "KADEME 3 BITTI"
fi
