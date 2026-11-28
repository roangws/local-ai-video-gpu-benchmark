#!/usr/bin/env bash
# "How far can a 32 GB card go" with LTX-2.5 (official ltx-pipelines options only).
# Usage: opt_ltx.sh <tag> <usd_per_hour>
export BENCH=${BENCH:-$HOME/bench}
TAG=$1; RATE=$2
L=$BENCH/logs; M=$BENCH/models/ltx-2.5; U=~/stage/user; mkdir -p $L $BENCH/scripts
cp ~/stage/*.py ~/stage/*.sh $BENCH/scripts/ 2>/dev/null
ph() { echo "$(date -u +%FT%TZ) $*" >> $L/phases.log; }
ph "opt setup start"; bash $BENCH/scripts/setup_ltx.sh > $L/setup_ltx.out 2>&1
export PATH="$HOME/.local/bin:$PATH" HF_XET_HIGH_PERFORMANCE=1
for f in vae/ltx-2.5-video-vae-conv-bf16.safetensors diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors; do
  uvx -q --from "huggingface_hub[hf_xet]" hf download Lightricks/LTX-2.5 $f --local-dir $M >/dev/null 2>>$L/download_errors.log
done
# One-line fix: with --spatial-upscalings 2 and no temporal rounds the epilogue gets a single seam [0]
# and the tile planner raises "boundaries must start at 0 and hold at least one segment".
LAY=$BENCH/LTX-2/packages/ltx-pipelines/src/ltx_pipelines/dfr_helpers/layout.py
grep -q "single-window canvas" $LAY || python3 - "$LAY" <<'EOF'
import sys
p=sys.argv[1]; s=open(p).read()
s=s.replace('''    return list(split_at_seams(seams, num_tiles, overlap)(dim_size).intervals)''','''    if len(tuple(seams)) < 2:  # single-window canvas: one segment covering the whole dimension
        seams = (0, dim_size - 1)
    return list(split_at_seams(seams, num_tiles, overlap)(dim_size).intervals)''',1)
open(p,'w').write(s)
EOF
ph "opt setup end"
run() { # label frames W H image(optional, '-') extra...
  local lab=$1 fr=$2 w=$3 h=$4 img=$5; shift 5
  ph "$lab start"
  if [ "$img" = "-" ]; then
    LTX_PIPE=dfr LTX_FRAMES=$fr LTX_W=$w LTX_H=$h bash $BENCH/scripts/run_ltx_all.sh ${TAG}_$lab $RATE "$@"
  else
    LTX_PIPE=dfr LTX_FRAMES=$fr LTX_W=$w LTX_H=$h LTX_IMAGE=$U/$img LTX_PROMPT_FILE=$U/prompt_en.txt \
      bash $BENCH/scripts/run_ltx_all.sh ${TAG}_$lab $RATE "$@"
  fi
  ph "$lab end"
}
CONV="--video-vae-path $M/vae/ltx-2.5-video-vae-conv-bf16.safetensors"
TU="--temporal-upscalings 1 --temporal-upsampler-path $M/latent_upscale_models/ltx-2.5-latent-temporal-upscaler-x2-bf16-1.0.safetensors"
# 1) Rogério EN 4K x 8 s via the official low-memory 4K epilogue (stage 2 at half res, tiled 4K pass)
run opt_rogerio_en_4k_8s_su2 193 3840 2176 first-16x9-1080.png --offload cpu --spatial-upscalings 2
# 2) SF prompt 4K x 10 s, same low-memory path
run opt_ltx25_dfr_4k_10s_su2 241 3840 2176 - --offload cpu --spatial-upscalings 2
# 3) SF prompt 4K 48 fps with the lighter conv VAE decoder (the DiffVAE decode does not fit 32 GB)
run opt_ltx25_dfr_4k_48fps_convvae 121 3840 2176 - --offload cpu $TU $CONV
# 4) Speed: FP8 weight cast (half the bytes streamed from CPU each step)
run opt_ltx25_dfr_4k_fp8 121 3840 2176 - --offload cpu --quantization fp8-cast
# 5) Speed: pre-quantized NVFP4 transformer (18.7 GB, may fit fully in VRAM)
run opt_ltx25_dfr_4k_nvfp4 121 3840 2176 - --quantization nvfp4-prequant --transformer-path $M/diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors
touch ~/opt_done
