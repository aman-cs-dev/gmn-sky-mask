#!/bin/bash
# Fill /home/analysis/mask_data with flat.bmp / mask.bmp ONLY where a camera is missing one (or has an empty one).
# Existing non-empty files are never touched. Searches metadata archives first, then imgdata, then detected, newest -> oldest.
#   bash fill_missing.sh        # dry run: just lists what is missing
#   bash fill_missing.sh go     # actually extract the missing files
SRC=${SRC:-/srv/meteor-ro/rms}
DST=${DST:-/home/analysis/mask_data}
LOG=${LOG:-$HOME/fill_missing_log.csv}
GO=$1
[ -d "$DST" ] || { echo "destination $DST does not exist"; exit 1; }
n_missing=0; n_filled=0; n_notfound=0
for cam in "$SRC"/*/; do
  c=$(basename "$cam")
  need=()
  [ -s "$DST/$c/flat.bmp" ] || need+=(flat.bmp)
  [ -s "$DST/$c/mask.bmp" ] || need+=(mask.bmp)
  [ ${#need[@]} -eq 0 ] && continue
  n_missing=$((n_missing+1))
  echo "MISSING $c: ${need[*]}"
  [ "$GO" = go ] || continue
  found=0
  for t in metadata imgdata detected; do
    for a in $(ls "$cam"processed/*_${t}.tar.bz2 2>/dev/null | sort -r); do
      list=$(tar -tjf "$a" 2>/dev/null)
      ok=1
      for f in "${need[@]}"; do grep -qE "(^|/)${f//./\\.}\$" <<< "$list" || ok=0; done
      if [ $ok = 1 ]; then
        mkdir -p "$DST/$c"
        for f in "${need[@]}"; do
          tar -xjf "$a" -C "$DST/$c" --transform='s|.*/||' --wildcards "*$f"
        done
        echo "$c,${need[*]},$(basename "$a")" >> "$LOG"
        found=1; n_filled=$((n_filled+1)); break 2
      fi
    done
  done
  [ $found = 1 ] || { echo "$c,${need[*]},NOT_FOUND" >> "$LOG"; n_notfound=$((n_notfound+1)); }
done
echo "cameras needing files: $n_missing   filled: $n_filled   not found anywhere: $n_notfound   (log: $LOG)"
