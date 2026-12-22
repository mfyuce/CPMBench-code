#!/usr/bin/env bash
# k_ctl_cmp.sh <yeniden_uretilen_dizin> <referans_dizin>: her *.jsonl bayt bayt esit, dosya sayisi esit ve > 0
set -eo pipefail
N=$1; B=$2
n=$(ls "$N"/s*.jsonl 2>/dev/null | grep -vc '\.ann\.jsonl$' || true); b=$(ls "$B"/s*.jsonl | grep -vc '\.ann\.jsonl$' || true)
[ "$n" -gt 0 ] || { echo "HATA: $N bos"; exit 1; }
[ "$n" = "$b" ] || { echo "HATA: senaryo dosyasi sayisi $n != $b"; exit 1; }
for f in "$N"/*.jsonl; do cmp "$f" "$B/$(basename "$f")" || { echo "UYUSMAZLIK $f"; exit 1; }; done
echo "ctl_cmp: $n dosya birebir"
