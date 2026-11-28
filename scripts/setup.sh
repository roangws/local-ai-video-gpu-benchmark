#!/usr/bin/env bash
# Instance setup for the video benchmark. Idempotent: safe to re-run.
# Usage on instance: bash setup.sh [hunyuan|wan|all]
set -uo pipefail
WHAT="${1:-all}"
COMFY_COMMIT=7c78b5641ab2d6cb7f7766a183a8a43a59de0a8b   # ComfyUI master 2026-11-26 (v0.46.0)

# Pick the filesystem with the most free space for the work dir.
if [ -z "${BENCH:-}" ]; then
  BEST=$(df -P -B1 2>/dev/null | awk 'NR>1 && $6 !~ /^\/(proc|sys|dev|run|boot)/ {print $4, $6}' | sort -nr | head -1 | awk '{print $2}')
  if [ -w "$BEST" ]; then BENCH="$BEST/bench"; else BENCH="$HOME/bench"; fi
  [ "$BEST" = "/" ] && BENCH="$HOME/bench"
fi
mkdir -p "$BENCH" 2>/dev/null || { sudo mkdir -p "$BENCH" && sudo chown "$(id -u):$(id -g)" "$BENCH"; }
echo "$BENCH" > "$HOME/.bench_dir"
cd "$BENCH"
LOG="$BENCH/logs"; mkdir -p "$LOG"
exec > >(tee -a "$LOG/setup.log") 2>&1
echo "=== setup $(date -u +%FT%TZ) what=$WHAT bench=$BENCH"

# ---- system info (once) ----
if [ ! -f "$LOG/system_info.txt" ]; then
  {
    echo "## nvidia-smi"; nvidia-smi
    echo "## GPU query"; nvidia-smi --query-gpu=name,pci.device_id,pci.sub_device_id,vbios_version,driver_version,memory.total,power.limit,power.default_limit,power.max_limit,clocks.max.graphics,clocks.max.memory --format=csv
    echo "## nvidia-smi -q (product)"; nvidia-smi -q | grep -iE "Product Name|Product Brand|Product Architecture|Board Part Number|GPU Part Number|Max Power Limit|Default Power Limit|Current Power Limit|VBIOS|Driver Version|CUDA Version"
    echo "## CPU"; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"
    echo "## RAM"; free -g
    echo "## Disk"; df -h
    echo "## OS"; cat /etc/os-release | head -3; uname -r
  } > "$LOG/system_info.txt" 2>&1
fi
cat "$LOG/system_info.txt" | head -60

# ---- python env ----
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

if [ ! -d ComfyUI ]; then
  git clone -q https://github.com/comfyanonymous/ComfyUI.git && (cd ComfyUI && git checkout -q $COMFY_COMMIT)
fi
cd ComfyUI
if [ ! -x .venv/bin/python ]; then
  uv venv -q -p 3.12 .venv
fi
. .venv/bin/activate
if ! python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  if [ "${DRV:-0}" -ge 580 ]; then IDX=cu130; else IDX=cu128; fi
  echo "driver major=$DRV -> torch index $IDX"
  uv pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/$IDX
  uv pip install -q -r requirements.txt
  uv pip install -q "huggingface_hub[hf_xet]" imageio-ffmpeg nvidia-ml-py psutil
fi
python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
print("vram GB", round(torch.cuda.get_device_properties(0).total_memory/1e9,2))
EOF

# ---- model downloads ----
export HF_XET_HIGH_PERFORMANCE=1
MODELS="$BENCH/ComfyUI/models"
dl() { # repo path_in_repo dest_subdir
  local repo="$1" f="$2" sub="$3" name; name=$(basename "$f")
  mkdir -p "$MODELS/$sub"
  if [ -s "$MODELS/$sub/$name" ] && [ ! -f "$MODELS/$sub/$name.partial" ]; then echo "have $name"; return 0; fi
  touch "$MODELS/$sub/$name.partial"
  for try in 1 2 3; do
    if hf download "$repo" "$f" --local-dir "$BENCH/hf/$repo" >/dev/null 2>>"$LOG/download_errors.log"; then
      ln -sf "$BENCH/hf/$repo/$f" "$MODELS/$sub/$name"; rm -f "$MODELS/$sub/$name.partial"
      echo "done $name $(du -h "$BENCH/hf/$repo/$f" | cut -f1) $(date -u +%T)"; return 0
    fi
    echo "retry $try $name"; sleep 10
  done
  echo "FAILED $name"; return 1
}
HY=Comfy-Org/Hunyuan-Video-1.5
WAN=Comfy-Org/Wan-2.2
T0=$(date +%s)
PIDS=()
if [ "$WHAT" = "hunyuan" ] || [ "$WHAT" = "all" ]; then
  dl $HY split_files/diffusion_models/hunyuanvideo1.5_720p_t2v_fp16.safetensors diffusion_models & PIDS+=($!)
  dl $HY split_files/diffusion_models/hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors diffusion_models & PIDS+=($!)
  dl $HY split_files/text_encoders/qwen_2.5_vl_7b.safetensors text_encoders & PIDS+=($!)
  dl $HY split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors text_encoders & PIDS+=($!)
  dl $HY split_files/vae/hunyuanvideo15_vae_fp16.safetensors vae & PIDS+=($!)
  dl $HY split_files/latent_upscale_models/hunyuanvideo15_latent_upsampler_1080p.safetensors latent_upscale_models & PIDS+=($!)
  wait "${PIDS[@]}"; PIDS=()
fi
if [ "$WHAT" = "wan" ] || [ "$WHAT" = "all" ]; then
  dl $WAN split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors diffusion_models & PIDS+=($!)
  dl $WAN split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp16.safetensors diffusion_models & PIDS+=($!)
  dl $WAN split_files/text_encoders/umt5_xxl_fp16.safetensors text_encoders & PIDS+=($!)
  dl $WAN split_files/vae/wan_2.1_vae.safetensors vae & PIDS+=($!)
  wait "${PIDS[@]}"; PIDS=()
fi
echo "downloads($WHAT) took $(( $(date +%s) - T0 ))s"
ls -laL "$MODELS"/{diffusion_models,text_encoders,vae,latent_upscale_models} 2>/dev/null | grep -v "^total"
df -h "$BENCH" | tail -1
echo "=== setup done $(date -u +%FT%TZ)"
