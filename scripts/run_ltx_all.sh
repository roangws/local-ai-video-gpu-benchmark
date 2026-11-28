#!/usr/bin/env bash
# Start the 1 Hz monitor, run LTX-2.5 once, mark done. Usage: run_ltx_all.sh <label> <usd_per_hour> [extra args]
unset LD_LIBRARY_PATH
BENCH=$(cat "$HOME/.bench_dir"); mkdir -p "$BENCH/logs"
PY="$BENCH/LTX-2/.venv/bin/python"
pgrep -f "[m]onitor.py" >/dev/null || nohup "$PY" "$BENCH/scripts/monitor.py" "$BENCH/logs/monitor.csv" ltx_pipelines >/dev/null 2>&1 &
rm -f "$HOME/runs_done"
echo "$(date -u +%FT%TZ) start $1" >> "$BENCH/logs/run_all.log"
"$PY" "$BENCH/scripts/run_ltx.py" "$@" >> "$BENCH/logs/run_all.log" 2>&1
echo "$(date -u +%FT%TZ) end $1 rc=$?" >> "$BENCH/logs/run_all.log"
touch "$HOME/runs_done"
