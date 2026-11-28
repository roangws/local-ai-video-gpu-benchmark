#!/usr/bin/env bash
# MiniMax H3 setup: ComfyUI master (H3 + latent upscaler support) + full BF16 weights.
# Usage: setup_h3.sh [768p|2k]   (2k also fetches the community Regenerate-2K files)
set -uo pipefail
WHAT=${1:-2k}
COMFY_COMMIT=a14e815c1f72dff6fe57646c615d217f63da7c61   # ComfyUI master 2026-11-27
export BENCH=${BENCH:-$(cat ~/.bench_dir 2>/dev/null || echo $HOME/bench)}
echo "$BENCH" > ~/.bench_dir; cd "$BENCH"
LOG=$BENCH/logs; mkdir -p $LOG
exec > >(tee -a "$LOG/setup_h3.log") 2>&1
echo "=== setup_h3 $(date -u +%FT%TZ) $WHAT"
unset LD_LIBRARY_PATH
export PATH="$HOME/.local/bin:$PATH" UV_CACHE_DIR="$BENCH/uv-cache" HF_XET_HIGH_PERFORMANCE=1
# Free disk: LTX weights are no longer needed on this machine.
[ -f ~/ltx_done ] && rm -rf "$BENCH/models/ltx-2.5" "$BENCH/uv-cache" && echo "removed LTX weights"
df -h "$BENCH" | tail -1

if [ ! -d ComfyUI ]; then git clone -q https://github.com/comfyanonymous/ComfyUI.git; fi
(cd ComfyUI && git fetch -q origin && git checkout -q $COMFY_COMMIT && git log -1 --format='ComfyUI %h %cs')
cd ComfyUI
if [ ! -x .venv/bin/python ]; then uv venv -q -p 3.12 .venv; fi
. .venv/bin/activate
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -ge 580 ]; then IDX=cu130; else IDX=cu128; fi
  uv pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/$IDX
fi
uv pip install -q -r requirements.txt
uv pip install -q "huggingface_hub[hf_xet]" imageio-ffmpeg nvidia-ml-py psutil aiohttp
python -c "import torch; print('torch', torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"

MD="$BENCH/ComfyUI/models"
dl() { # repo path subdir
  local repo=$1 f=$2 sub=$3 name; name=$(basename "$f"); mkdir -p "$MD/$sub"
  [ -s "$MD/$sub/$name" ] && { echo "have $name"; return 0; }
  for t in 1 2 3; do
    if hf download "$repo" "$f" --local-dir "$BENCH/hf/$repo" >/dev/null 2>>"$LOG/download_errors.log"; then
      ln -sf "$BENCH/hf/$repo/$f" "$MD/$sub/$name"; echo "done $name $(du -hL "$MD/$sub/$name" | cut -f1) $(date -u +%T)"; return 0; fi
    echo "retry $t $name"; sleep 10
  done; echo "FAILED $name"; return 1
}
T0=$(date +%s); P=()
H=Comfy-Org/MiniMax-H3
if [ "${H3_VARIANT:-full}" = "compact" ]; then
  # Official consumer-GPU set from the ComfyUI template: int8 pruned DiT + NVFP4 text encoder.
  dl $H diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors diffusion_models & P+=($!)
  dl $H text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors text_encoders & P+=($!)
elif [ "${H3_VARIANT:-full}" = "lite" ]; then
  # For 32 GB cards with ~62 GB RAM: pruned BF16 DiT (differs only in AdaLN branches) + int8 text encoder.
  dl $H diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors diffusion_models & P+=($!)
  dl $H text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors text_encoders & P+=($!)
else
  dl $H diffusion_models/minimax_h3_fl2va_bf16.safetensors diffusion_models & P+=($!)
  dl $H text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors text_encoders & P+=($!)
fi
dl $H vae/minimax_h3_video_vae_fp16.safetensors vae & P+=($!)
dl $H vae/minimax_h3_audio_vae_fp32.safetensors vae & P+=($!)
if [ "$WHAT" = "2k" ]; then
  dl Efficient-Large-Model/Open-H3-Regenerate-2K latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors latent_upscale_models & P+=($!)
  dl Kijai/MiniMax-H3-experimental loras/minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors loras & P+=($!)
  dl lightx2v/Minimax-h3-Turbo minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors loras & P+=($!)
  dl Alissonerdx/Minimax-H3-ComfyUI loras/minimax_h3_lms_v1.0_r64.safetensors loras & P+=($!)
fi
wait "${P[@]}"
echo "downloads took $(( $(date +%s) - T0 ))s"; df -h "$BENCH" | tail -1
echo "=== setup_h3 done $(date -u +%FT%TZ)"
