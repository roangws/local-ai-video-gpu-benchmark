#!/usr/bin/env python3
"""Run the official LTX-2.5 DFR pipeline (Lightricks ltx-pipelines, "production quality")
once, at UHD 4K, BF16, and write result.json in the same format as run_bench.py.

Usage: python run_ltx.py <label> <usd_per_hour> [extra pipeline args, e.g. --offload cpu]
Outputs go to $BENCH/results/<label>/
"""
import json, os, re, subprocess, sys, time

BENCH = open(os.path.expanduser("~/.bench_dir")).read().strip()
M = f"{BENCH}/models/ltx-2.5"
PROMPT = ("A photorealistic cinematic tracking shot of a person walking through downtown "
          "San Francisco at night after rainfall. Natural human movement, realistic facial "
          "features, detailed clothing, physically accurate reflections, atmospheric lighting, "
          "shallow depth of field, and smooth professional camera movement. High-end cinema "
          "production quality, realistic textures, and strong temporal consistency.")
SEED, FPS = 42, 24
W = int(os.environ.get("LTX_W", "3840")); H = int(os.environ.get("LTX_H", "2176"))
if os.environ.get("LTX_PROMPT_FILE"):
    PROMPT = open(os.environ["LTX_PROMPT_FILE"]).read().strip()
FRAMES = int(os.environ.get("LTX_FRAMES", "121"))  # 8k+1; 241 = 10 s


def peaks(t0, t1):
    rows = []
    p = f"{BENCH}/logs/monitor.csv"
    if os.path.exists(p):
        for line in open(p):
            if line.startswith("#"):
                continue
            v = line.strip().split(",")
            try:
                ts = float(v[0])
            except ValueError:
                continue
            if t0 <= ts <= t1:
                rows.append([float(x) for x in v])
    if not rows:
        return {}
    util = [r[3] for r in rows]
    busy = [u for u in util if u > 5]
    return {
        "samples": len(rows),
        "peak_vram_gib": round(max(r[1] for r in rows) / 1024, 2),
        "vram_total_gib": round(rows[0][2] / 1024, 2),
        "peak_sys_ram_used_gib": round(max(r[7] for r in rows) / 1024, 2),
        "sys_ram_total_gib": round(rows[0][8] / 1024, 2),
        "peak_comfy_rss_gib": round(max(r[9] for r in rows) / 1024, 2),
        "gpu_util_mean_pct": round(sum(util) / len(util), 1),
        "gpu_util_mean_when_busy_pct": round(sum(busy) / len(busy), 1) if busy else 0,
        "peak_power_w": max(r[4] for r in rows),
        "peak_temp_c": max(r[5] for r in rows),
    }


def probe(path):
    try:
        import av
        out = []
        with av.open(path) as c:
            for s in c.streams:
                d = {"codec_type": s.type, "codec_name": s.codec_context.name,
                     "duration": float(s.duration * s.time_base) if s.duration else None}
                if s.type == "video":
                    n = s.frames or sum(1 for _ in c.demux(s) if _.size)
                    d.update(width=s.codec_context.width, height=s.codec_context.height,
                             r_frame_rate=str(s.average_rate), nb_frames=n)
                out.append(d)
        return out
    except Exception as e:
        return [{"error": str(e)}]


def main():
    label, rate, extra = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
    res_dir = f"{BENCH}/results/{label}"
    os.makedirs(res_dir, exist_ok=True)
    out_mp4 = f"{res_dir}/final-video.mp4"
    pipe = os.environ.get("LTX_PIPE", "dfr")  # dfr = DFRPipeline (production quality), distilled = DistilledPipeline
    mod = {"dfr": "ltx_pipelines.dfr_pipeline", "distilled": "ltx_pipelines.distilled"}[pipe]
    cmd = [f"{BENCH}/LTX-2/.venv/bin/python", "-m", mod,
           "--transformer-path", f"{M}/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
           "--text-encoder-path", f"{M}/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
           "--video-vae-path", f"{M}/vae/ltx-2.5-video-vae-bf16.safetensors",
           "--audio-vae-path", f"{M}/vae/ltx-2.5-audio-vae-bf16.safetensors",
           "--spatial-upsampler-path", f"{M}/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
           "--width", str(W), "--height", str(H), "--num-frames", str(FRAMES), "--frame-rate", str(FPS),
           "--seed", str(SEED), "--prompt", PROMPT, "--output-path", out_mp4] + extra
    if os.environ.get("LTX_IMAGE"):  # image-to-video: condition frame 0 at full strength
        cmd += ["--image", os.environ["LTX_IMAGE"], "0", "1.0"]
    if pipe == "dfr":
        cmd += ["--detailing-lora", f"{M}/ltx-2.5-22b-ic-lora-pixel-spatial-upscaler-x2-1.0.safetensors"]
    json.dump({"cmd": cmd}, open(f"{res_dir}/workflow.json", "w"), indent=1)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTHONUNBUFFERED="1")
    env.pop("LD_LIBRARY_PATH", None)
    log_path = f"{res_dir}/pipeline.log"
    t0 = time.time()
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, cwd=f"{BENCH}/LTX-2", env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(f"{time.time() - t0:8.1f} {line}")
        rc = p.wait()
    t1 = time.time()
    ok = rc == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 0
    streams = probe(out_mp4) if ok else []
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    vids = {}
    if v:
        nb = int(v.get("nb_frames") or 0)
        vfps = eval(v.get("r_frame_rate", str(FPS))) if v.get("r_frame_rate") else FPS
        vids["final-video"] = {"file": "final-video.mp4", "frames": nb, "fps": round(float(vfps), 3),
                               "seconds": round(nb / float(vfps), 2), "width": v.get("width"), "height": v.get("height"),
                               "audio": a.get("codec_name")}
    res = {"label": label, "workflow": mod, "start_unix": t0, "end_unix": t1,
           "wall_seconds": round(t1 - t0, 1), "usd_per_hour": rate,
           "est_cost_usd": round((t1 - t0) / 3600 * rate, 3), "returncode": rc, "success": ok,
           "extra_args": extra, "videos": vids, "streams": streams, "resources": peaks(t0, t1)}
    json.dump(res, open(f"{res_dir}/result.json", "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("label", "success", "wall_seconds", "est_cost_usd", "resources", "videos")}, indent=1))


if __name__ == "__main__":
    main()
