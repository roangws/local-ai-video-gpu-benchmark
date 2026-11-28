#!/usr/bin/env bash
# Start ComfyUI (BF16 diffusion model + BF16 text encoder, PyTorch SDPA attention)
# and the 1 Hz resource monitor. Usage: bash start_comfy.sh [extra comfy args]
# The AWS DLAMI exports LD_LIBRARY_PATH=/usr/local/cuda-13.2/... with a system cuDNN that
# mismatches the cuDNN wheel bundled with PyTorch (CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH).
unset LD_LIBRARY_PATH
BENCH=$(cat "$HOME/.bench_dir"); cd "$BENCH/ComfyUI"; . .venv/bin/activate
mkdir -p "$BENCH/logs"
pgrep -f "monitor.py" >/dev/null || nohup python "$BENCH/scripts/monitor.py" "$BENCH/logs/monitor.csv" >/dev/null 2>&1 &
if ! pgrep -f "main.py --listen 127.0.0.1 --port 8188" >/dev/null; then
  nohup python main.py --listen 127.0.0.1 --port 8188 --bf16-unet --bf16-text-enc "$@" \
      >> "$BENCH/logs/comfyui.log" 2>&1 &
fi
for i in $(seq 1 120); do
  curl -s 127.0.0.1:8188/system_stats >/dev/null && { echo "comfy up"; curl -s 127.0.0.1:8188/system_stats | head -c 600; echo; exit 0; }
  sleep 2
done
echo "comfy failed to start"; tail -50 "$BENCH/logs/comfyui.log"; exit 1
