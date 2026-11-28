#!/usr/bin/env bash
# Setup + run MiniMax H3 (768p official, then community 2K; ComfyUI caches the 768p pass).
# Usage: run_h3.sh <tag> <usd_per_hour> [extra ComfyUI args]
TAG=$1; RATE=$2; shift 2
export BENCH=${BENCH:-$HOME/bench}; echo "$BENCH" > ~/.bench_dir
L=$BENCH/logs; mkdir -p $L $BENCH/workflows ~/scripts
cp ~/stage/*.py ~/stage/*.sh ~/scripts/ 2>/dev/null; cp ~/stage/*.py ~/stage/*.sh $BENCH/scripts/ 2>/dev/null
cp ~/stage/minimax_h3_*.json $BENCH/workflows/
if [ "${H3_VARIANT:-full}" = "lite" ]; then
  sed -i 's/minimax_h3_fl2va_bf16.safetensors/minimax_h3_fl2va_pruned_bf16.safetensors/g; s/qwen3vl_32b_minimax_h3_bf16.safetensors/qwen3vl_32b_minimax_h3_int8_convrot.safetensors/g' $BENCH/workflows/minimax_h3_*.json
fi
FLAGS="--bf16-unet --bf16-text-enc"
if [ "${H3_VARIANT:-full}" = "compact" ]; then
  sed -i 's/minimax_h3_fl2va_bf16.safetensors/minimax_h3_fl2va_pruned_int8_convrot.safetensors/g; s/qwen3vl_32b_minimax_h3_bf16.safetensors/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors/g' $BENCH/workflows/minimax_h3_*.json
  FLAGS=""   # quantized weights: let ComfyUI pick compute dtypes, as the template does
fi
ph() { echo "$(date -u +%FT%TZ) $*" >> $L/phases.log; }
rm -f ~/h3_done
pkill -f "[m]onitor.py"
ph "h3 setup start"; bash ~/scripts/setup_h3.sh 2k > $L/setup_h3.out 2>&1; ph "h3 setup end"
unset LD_LIBRARY_PATH
cd $BENCH/ComfyUI; . .venv/bin/activate
nohup python $BENCH/scripts/monitor.py $L/monitor.csv >/dev/null 2>&1 &
nohup python main.py --listen 127.0.0.1 --port 8188 $FLAGS "$@" >> $L/comfyui_h3.log 2>&1 &
for i in $(seq 1 180); do curl -s 127.0.0.1:8188/system_stats >/dev/null && break; sleep 2; done
cd ~/scripts
for wf in 768p 768p_2k; do
  ph "h3 $wf start"
  python run_bench.py $BENCH/workflows/minimax_h3_t2v_$wf.json ${TAG}_h3_$wf $RATE > $L/run_h3_$wf.out 2>&1
  ph "h3 $wf end rc=$?"
done
touch ~/h3_done
