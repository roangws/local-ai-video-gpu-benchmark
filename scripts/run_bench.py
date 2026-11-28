#!/usr/bin/env python3
"""Run one ComfyUI API workflow, time every node, encode frames to MP4, and
write a result JSON with peak VRAM / RAM / GPU utilisation from monitor.csv.

Usage: python run_bench.py <workflow.json> <label> <usd_per_hour>
Outputs go to $BENCH/results/<label>/
"""
import asyncio, glob, json, os, shutil, subprocess, sys, time, uuid
import aiohttp

BENCH = open(os.path.expanduser("~/.bench_dir")).read().strip()
URL = "127.0.0.1:8188"
FPS = {"wan": 16, "hy": 24}


async def run(workflow, label):
    cid = str(uuid.uuid4())
    events = []
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"ws://{URL}/ws?clientId={cid}", max_msg_size=0, heartbeat=30) as ws:
            async with s.post(f"http://{URL}/prompt", json={"prompt": workflow, "client_id": cid}) as r:
                body = await r.json()
                if r.status != 200:
                    return {"error": body}, events
            pid = body["prompt_id"]
            events.append((time.time(), "submitted", pid))
            last_prog = 0
            while True:
                msg = await ws.receive(timeout=7200)
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        break
                    continue
                m = json.loads(msg.data)
                t, d = m.get("type"), m.get("data", {})
                if d.get("prompt_id") not in (None, pid):
                    continue
                if t == "executing":
                    events.append((time.time(), "executing", d.get("node")))
                    if d.get("node") is None:
                        break
                elif t == "progress":
                    now = time.time()
                    if now - last_prog > 30 or d.get("value") == d.get("max"):
                        events.append((now, "progress", f"{d.get('node')}:{d.get('value')}/{d.get('max')}"))
                        last_prog = now
                elif t in ("execution_error", "execution_interrupted"):
                    events.append((time.time(), t, d))
                    break
                elif t == "execution_success":
                    events.append((time.time(), t, None))
                    break
        async with s.get(f"http://{URL}/history/{pid}") as r:
            hist = (await r.json()).get(pid, {})
    return {"prompt_id": pid, "status": hist.get("status")}, events


def node_times(events, workflow):
    out, cur, t0 = [], None, None
    for t, kind, val in events:
        if kind == "executing":
            if cur is not None:
                out.append({"node": cur, "class": workflow.get(cur, {}).get("class_type"), "seconds": round(t - t0, 1)})
            cur, t0 = val, t
        elif kind in ("execution_success", "execution_error", "execution_interrupted") and cur is not None:
            out.append({"node": cur, "class": workflow.get(cur, {}).get("class_type"), "seconds": round(t - t0, 1)})
            cur = None
    return out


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


def encode(frames_dir, out_mp4, fps):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    frames = sorted(glob.glob(f"{frames_dir}/frame_*.png"))
    if not frames:
        return None
    lst = out_mp4 + ".txt"
    with open(lst, "w") as f:
        for fr in frames:
            f.write(f"file '{fr}'\nduration {1/fps:.6f}\n")
    # Visually lossless H.264 (CRF 12), yuv420p for universal playback, BT.709 tags.
    cmd = [ff, "-y", "-loglevel", "error", "-r", str(fps), "-pattern_type", "glob", "-i", f"{frames_dir}/frame_*.png",
           "-c:v", "libx264", "-preset", "slow", "-crf", "12", "-pix_fmt", "yuv420p",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
           "-movflags", "+faststart", out_mp4]
    subprocess.run(cmd, check=True)
    os.remove(lst)
    return len(frames)


def main():
    wf_path, label, rate = sys.argv[1], sys.argv[2], float(sys.argv[3])
    wf = json.load(open(wf_path))
    res_dir = f"{BENCH}/results/{label}"
    os.makedirs(res_dir, exist_ok=True)
    shutil.copy(wf_path, f"{res_dir}/workflow_api.json")
    # clear old frames for this workflow's prefixes
    for n in wf.values():
        if n["class_type"] == "SaveImage":
            d = f"{BENCH}/ComfyUI/output/{os.path.dirname(n['inputs']['filename_prefix'])}"
            shutil.rmtree(d, ignore_errors=True)
    t0 = time.time()
    info, events = asyncio.run(run(wf, label))
    t1 = time.time()
    res = {"label": label, "workflow": os.path.basename(wf_path), "start_unix": t0, "end_unix": t1,
           "wall_seconds": round(t1 - t0, 1), "usd_per_hour": rate,
           "est_cost_usd": round((t1 - t0) / 3600 * rate, 3), **info,
           "node_times": node_times(events, wf), "resources": peaks(t0, t1)}
    ok = any(k == "execution_success" for _, k, _ in events)
    res["success"] = ok
    fps = FPS["wan"] if "wan" in label.lower() else FPS["hy"]
    vids = {}
    for n in wf.values():
        if n["class_type"] == "SaveImage":
            pref = os.path.dirname(n["inputs"]["filename_prefix"])
            src = f"{BENCH}/ComfyUI/output/{pref}"
            try:
                cnt = encode(src, f"{res_dir}/{pref}.mp4", fps)
                if cnt:
                    vids[pref] = {"file": f"{pref}.mp4", "frames": cnt, "fps": fps, "seconds": round(cnt / fps, 2)}
            except Exception as e:
                vids[pref] = {"error": str(e)}
    res["videos"] = vids
    with open(f"{res_dir}/events.json", "w") as f:
        json.dump(events, f, indent=0, default=str)
    with open(f"{res_dir}/result.json", "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("label", "success", "wall_seconds", "est_cost_usd", "resources", "videos", "node_times")}, indent=1, default=str))


if __name__ == "__main__":
    main()
