#!/usr/bin/env python3
"""Build ComfyUI API-format workflows for MiniMax H3 text-to-video (+ native stereo audio).

Usage:
  python3 make_h3_workflows.py [OUT_DIR]                 # default OUT_DIR = ./workflows next to this script
  python3 make_h3_workflows.py [OUT_DIR] --validate COMFY_DIR
        statically checks every node's class_type, input names, link types and widget
        values against the node definitions in a ComfyUI checkout (no torch needed)
  python3 make_h3_workflows.py --models                  # print the model download list

768p pass (minimax_h3_t2v_768p.json), wired like the official ComfyUI template
video_minimax_h3_t2v.json with the turbo-LoRA switch OFF:
  UNETLoader -> BasicScheduler(simple, 20 steps, denoise 1) + KSamplerSelect(res_multistep)
  -> BasicGuider (CFG-distilled checkpoint: one forward per step, no negative prompt)
  -> SamplerCustomAdvanced on MiniMaxH3ImageToVideo's joint video+audio latent.
  No ModelSamplingMiniMaxH3 node: the template uses the checkpoint defaults
  (video shift 12, audio shift 3 = MiniMaxAI scheduler_config.json / audio_scheduler).
  Deviations from the template (for max quality): full BF16 DiT instead of pruned int8,
  BF16 Qwen3-VL-32B text encoder instead of nvfp4, fp16 video VAE instead of int8.
  1344x768 = official 768p 16:9 canvas. Length: template's duration formula with 5 s
  -> max(5, round(5*24)) = 120 -> snapped up to the 17k+5 grid = 124 frames (5.17 s @ 24 fps).
  121 is not on the grid (the node would snap it to 124 anyway).

2K pass (minimax_h3_t2v_768p_2k.json) -- NOT OFFICIAL. MiniMax's H3-Regenerate-2K is
API-only (not open-sourced). This reproduces the community "Open-H3-Regenerate-2K"
recipe (Efficient-Large-Model / NVlabs Sana sol-engine) with ComfyUI core nodes:
  LatentUpscaleModelLoader + MiniMaxH3LatentUpscaleWithModel (3D-conv latent upscaler) to
  2560x1440, base model + refiner/turbo v1.2/LMS-Sharp LoRAs (the three adapters of the
  recipe, each x1.0), Euler, CFG 1, ManualSigmas 0.909375, 6/7, 2/3, 0.
  The recipe holds the audio stream fixed during refinement, so the 2K video is muxed with
  the 768p pass's audio.
"""
import ast
import json
import os
import re
import sys

PROMPT = ("A photorealistic cinematic tracking shot of a person walking through downtown "
          "San Francisco at night after rainfall. Natural human movement, realistic facial "
          "features, detailed clothing, physically accurate reflections, atmospheric lighting, "
          "shallow depth of field, and smooth professional camera movement. High-end cinema "
          "production quality, realistic textures, and strong temporal consistency.")
SEED = 42
FPS = 24


def h3_length(seconds, fps=FPS):
    """The template's Math Expression: max(5, round(a*24)) + (5 - (max(5, round(a*24)) % 17)) % 17."""
    n = max(5, round(seconds * fps))
    return n + (5 - n % 17) % 17


LENGTH = h3_length(5)  # 124 frames
assert LENGTH == 124 and LENGTH % 17 == 5

# (ComfyUI models/ subfolder, HF repo, path in repo)
MODELS_768P = [
    ("diffusion_models", "Comfy-Org/MiniMax-H3", "diffusion_models/minimax_h3_fl2va_bf16.safetensors"),
    ("text_encoders", "Comfy-Org/MiniMax-H3", "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors"),
    ("vae", "Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_fp16.safetensors"),
    ("vae", "Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors"),
]
MODELS_2K = [
    ("latent_upscale_models", "Efficient-Large-Model/Open-H3-Regenerate-2K",
     "latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"),
    ("loras", "Kijai/MiniMax-H3-experimental", "loras/minimax_h3_open_regenerate_2k_refiner_rank_384_bf16.safetensors"),
    ("loras", "lightx2v/Minimax-h3-Turbo", "minimax_h3_fl2v_turbo_4step_v1.2_768p_comfyui_bf16.safetensors"),
    ("loras", "Alissonerdx/Minimax-H3-ComfyUI", "loras/minimax_h3_lms_v1.0_r64.safetensors"),
]


def fname(entry):
    return entry[2].rsplit("/", 1)[-1]


def h3_768p(prefix="h3_768p", steps=20, sampler="res_multistep", scheduler="simple",
            w=1344, h=768, length=LENGTH, save_video=True):
    unet, te, vae_v, vae_a = (fname(m) for m in MODELS_768P)
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": te, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae_v}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": vae_a}},
        # t2v: first_frame / last_frame are optional inputs and left unconnected
        "5": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
            "clip": ["2", 0], "vae": ["3", 0], "prompt": PROMPT, "width": w, "height": h, "length": length}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": sampler}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": scheduler, "steps": steps, "denoise": 1.0}},
        "9": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "10": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["6", 0], "guider": ["9", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["5", 1]}},
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["3", 0]}},
        "12": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["10", 0], "vae": ["4", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["11", 0], "filename_prefix": f"{prefix}/frame"}},
        "14": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["12", 0], "filename_prefix": f"{prefix}/audio", "format": "flac"}},
    }
    if save_video:
        g["15"] = {"class_type": "CreateVideo", "inputs": {"images": ["11", 0], "fps": float(FPS), "audio": ["12", 0]}}
        g["16"] = {"class_type": "SaveVideo", "inputs": {"video": ["15", 0], "filename_prefix": f"{prefix}/video",
                                                         "format": "auto", "format.codec": "auto"}}
    return g


def h3_768p_2k(prefix="h3_2k", w2k=2560, h2k=1440,
               sigmas="0.909375, 0.8571428571428571, 0.6666666666666666, 0.0", save_video=True):
    g = h3_768p(save_video=save_video)
    upscaler, refiner, turbo, sharp = (fname(m) for m in MODELS_2K)
    g.update({
        "20": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": upscaler}},
        "21": {"class_type": "MiniMaxH3LatentUpscaleWithModel", "inputs": {
            "model": ["20", 0], "samples": ["10", 0], "width": w2k, "height": h2k}},
        "22": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": refiner, "strength_model": 1.0}},
        "23": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["22", 0], "lora_name": turbo, "strength_model": 1.0}},
        "24": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["23", 0], "lora_name": sharp, "strength_model": 1.0}},
        "25": {"class_type": "ManualSigmas", "inputs": {"sigmas": sigmas}},
        "26": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "27": {"class_type": "BasicGuider", "inputs": {"model": ["24", 0], "conditioning": ["5", 0]}},
        "28": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
        "29": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["28", 0], "guider": ["27", 0], "sampler": ["26", 0], "sigmas": ["25", 0], "latent_image": ["21", 0]}},
        "30": {"class_type": "VAEDecode", "inputs": {"samples": ["29", 0], "vae": ["3", 0]}},
        "31": {"class_type": "SaveImage", "inputs": {"images": ["30", 0], "filename_prefix": f"{prefix}/frame"}},
        # audio: the 768p pass's track (the recipe does not regenerate audio)
        "32": {"class_type": "SaveAudioAdvanced", "inputs": {"audio": ["12", 0], "filename_prefix": f"{prefix}/audio", "format": "flac"}},
    })
    if save_video:
        g["33"] = {"class_type": "CreateVideo", "inputs": {"images": ["30", 0], "fps": float(FPS), "audio": ["12", 0]}}
        g["34"] = {"class_type": "SaveVideo", "inputs": {"video": ["33", 0], "filename_prefix": f"{prefix}/video",
                                                         "format": "auto", "format.codec": "auto"}}
    return g


WORKFLOWS = {
    "minimax_h3_t2v_768p.json": h3_768p,
    "minimax_h3_t2v_768p_2k.json": h3_768p_2k,
}


# ----------------------------------------------------------------------------------------------
# Static validation against a ComfyUI checkout (AST only: no imports of ComfyUI or torch)
# ----------------------------------------------------------------------------------------------

def _camel_to_type(name):
    if not isinstance(name, str):
        return "?"
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper()


def _const(node):
    # comfy.comfy_types.IO enum members (IO.CLIP == "CLIP"; IO.ANY == "*")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "IO":
        return "*" if node.attr == "ANY" else node.attr
    if isinstance(node, ast.Tuple):
        vals = [_const(e) for e in node.elts]
        return tuple(vals) if all(v is not None for v in vals) else None
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


class NodeDefs:
    def __init__(self, comfy_dir):
        self.dir = comfy_dir
        self.defs = {}
        self.named_lists = self._sampler_lists()
        files = [os.path.join(comfy_dir, "nodes.py")]
        ex = os.path.join(comfy_dir, "comfy_extras")
        files += sorted(os.path.join(ex, f) for f in os.listdir(ex) if f.endswith(".py"))
        for f in files:
            with open(f, encoding="utf-8-sig") as fh:
                try:
                    tree = ast.parse(fh.read())
                except SyntaxError as e:  # newer syntax than this interpreter: report, keep going
                    print(f"  (could not parse {os.path.relpath(f, comfy_dir)}: {e.msg}; use Python >= 3.10)")
                    continue
            self._scan_v3(tree, f)
            self._scan_v1(tree, f)

    def _sampler_lists(self):
        with open(os.path.join(self.dir, "comfy", "samplers.py")) as fh:
            tree = ast.parse(fh.read())
        out = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                t = n.targets[0].id
                if t == "KSAMPLER_NAMES":
                    out[t] = _const(n.value)
                elif t == "SCHEDULER_HANDLERS" and isinstance(n.value, ast.Dict):
                    out["SCHEDULER_NAMES"] = [_const(k) for k in n.value.keys]
                elif t == "SAMPLER_NAMES" and isinstance(n.value, ast.BinOp):
                    out[t] = ("KSAMPLER_NAMES", _const(n.value.right))
        if isinstance(out.get("SAMPLER_NAMES"), tuple):
            out["SAMPLER_NAMES"] = out["KSAMPLER_NAMES"] + out["SAMPLER_NAMES"][1]
        return out

    def _options(self, node):
        if node is None:
            return None
        v = _const(node)
        if isinstance(v, list):
            return v
        alias = {"SAMPLERS": "SAMPLER_NAMES", "SCHEDULERS": "SCHEDULER_NAMES"}  # comfy.samplers.KSampler.*
        if isinstance(node, ast.Attribute) and alias.get(node.attr, node.attr) in self.named_lists:
            return self.named_lists[alias.get(node.attr, node.attr)]
        return "dynamic"  # e.g. folder_paths.get_filename_list(...)

    # V3 nodes: io.Schema(node_id="X", inputs=[io.T.Input("name", ...)], outputs=[io.T.Output(...)])
    def _scan_v3(self, tree, path):
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "Schema"):
                continue
            kw = {k.arg: k.value for k in n.keywords}
            node_id = _const(kw.get("node_id"))
            if not isinstance(node_id, str):
                continue
            inputs = {}
            for el in getattr(kw.get("inputs"), "elts", []):
                if not (isinstance(el, ast.Call) and getattr(el.func, "attr", None) == "Input" and el.args):
                    continue
                name = _const(el.args[0])
                tname = getattr(el.func.value, "attr", None)
                if tname is None:
                    continue
                ikw = {k.arg: k.value for k in el.keywords}
                spec = {"type": _camel_to_type(tname), "optional": bool(_const(ikw.get("optional"))) or bool(_const(ikw.get("hidden")))}
                for key in ("min", "max", "step"):
                    if key in ikw:
                        spec[key] = _const(ikw[key])
                if tname == "Combo":
                    spec["options"] = self._options(ikw.get("options"))
                if tname == "DynamicCombo":
                    spec["options"] = [_const(o.args[0]) for o in getattr(ikw.get("options"), "elts", [])]
                if name is not None:
                    inputs[name] = spec
            outputs = []
            for el in getattr(kw.get("outputs"), "elts", []):
                if isinstance(el, ast.Call) and getattr(el.func, "attr", None) == "Output":
                    outputs.append(_camel_to_type(getattr(el.func.value, "attr", "?")))
            self.defs.setdefault(node_id, {"api": "v3", "file": os.path.relpath(path, self.dir), "inputs": inputs, "outputs": outputs})

    # V1 nodes: NODE_CLASS_MAPPINGS + INPUT_TYPES / RETURN_TYPES
    def _scan_v1(self, tree, path):
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        mapping = {}
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "NODE_CLASS_MAPPINGS" for t in n.targets) \
                    and isinstance(n.value, ast.Dict):
                for k, v in zip(n.value.keys, n.value.values):
                    if isinstance(v, ast.Name):
                        mapping[_const(k)] = v.id
        for node_id, cname in mapping.items():
            cls, inputs, outputs = classes.get(cname), {}, []
            chain = [cls]
            while chain[-1] is not None and not any(isinstance(b, ast.FunctionDef) and b.name == "INPUT_TYPES" for b in chain[-1].body):
                base = chain[-1].bases[0].id if chain[-1].bases and isinstance(chain[-1].bases[0], ast.Name) else None
                chain.append(classes.get(base))
            src = chain[-1]
            for c in [cls, src]:
                for b in (c.body if c else []):
                    if isinstance(b, ast.Assign) and any(getattr(t, "id", None) == "RETURN_TYPES" for t in b.targets) and not outputs:
                        outputs = list(_const(b.value) or [])
            fn = next((b for b in (src.body if src else []) if isinstance(b, ast.FunctionDef) and b.name == "INPUT_TYPES"), None)
            ret = next((r for r in ast.walk(fn) if isinstance(r, ast.Return)), None) if fn else None
            if ret is not None and isinstance(ret.value, ast.Dict):
                for sk, sv in zip(ret.value.keys, ret.value.values):
                    sect = _const(sk)
                    if sect not in ("required", "optional") or not isinstance(sv, ast.Dict):
                        continue
                    for ik, iv in zip(sv.keys, sv.values):
                        first = iv.elts[0] if isinstance(iv, ast.Tuple) and iv.elts else iv
                        opts = iv.elts[1] if isinstance(iv, ast.Tuple) and len(iv.elts) > 1 else None
                        t = _const(first)
                        spec = {"optional": sect == "optional"}
                        if isinstance(t, str):
                            spec["type"] = t
                        else:
                            spec["type"], spec["options"] = "COMBO", self._options(first)
                        if isinstance(opts, ast.Dict):
                            for ok, ov in zip(opts.keys, opts.values):
                                if _const(ok) in ("min", "max", "step"):
                                    spec[_const(ok)] = _const(ov)
                        inputs[_const(ik)] = spec
            self.defs.setdefault(node_id, {"api": "v1", "file": os.path.relpath(path, self.dir), "inputs": inputs, "outputs": outputs})


def validate(graph, defs):
    errors, lines = [], []
    for nid, node in sorted(graph.items(), key=lambda kv: int(kv[0])):
        ct = node["class_type"]
        d = defs.defs.get(ct)
        if d is None:
            errors.append(f"[{nid}] unknown class_type {ct}")
            continue
        notes = []
        for name, val in node["inputs"].items():
            base = name.split(".")[0]
            spec = d["inputs"].get(name)
            if spec is None and "." in name and d["inputs"].get(base, {}).get("type") == "DYNAMIC_COMBO":
                notes.append(f"{name}={val!r}(nested dynamic)")
                continue
            if spec is None:
                errors.append(f"[{nid}] {ct}: unknown input '{name}'")
                continue
            t = spec["type"]
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                src = graph.get(val[0])
                if src is None:
                    errors.append(f"[{nid}] {ct}.{name}: link to missing node {val[0]}")
                    continue
                souts = defs.defs.get(src["class_type"], {}).get("outputs", [])
                st = souts[val[1]] if val[1] < len(souts) else None
                ok = st == t or t == "*"
                notes.append(f"{name}<-[{val[0]}:{val[1]}]{st}" + ("" if ok else f" != {t}"))
                if not ok:
                    errors.append(f"[{nid}] {ct}.{name}: link type {st} != {t}")
                continue
            ok = True
            if t == "INT":
                ok = isinstance(val, int) and not isinstance(val, bool)
            elif t == "FLOAT":
                ok = isinstance(val, (int, float)) and not isinstance(val, bool)
            elif t == "STRING":
                ok = isinstance(val, str)
            elif t == "BOOLEAN":
                ok = isinstance(val, bool)
            elif t in ("COMBO", "DYNAMIC_COMBO"):
                opts = spec.get("options")
                if isinstance(opts, list):
                    ok = val in opts
                else:
                    notes.append(f"{name}={val!r}(file list, checked at runtime)")
                    continue
            if t in ("INT", "FLOAT") and ok:
                lo, hi, step = spec.get("min"), spec.get("max"), spec.get("step")
                if lo is not None and val < lo or hi is not None and val > hi:
                    ok = False
                if ok and t == "INT" and step and lo is not None and (val - lo) % step:
                    notes.append(f"{name}: off the UI step grid ({val}-{lo})%{step}")
            notes.append(f"{name}={val!r}" if len(repr(val)) < 40 else f"{name}=<{type(val).__name__} {len(val)}>")
            if not ok:
                errors.append(f"[{nid}] {ct}.{name}={val!r} invalid for {t} {spec}")
        for name, spec in d["inputs"].items():
            if not spec.get("optional") and name not in node["inputs"]:
                errors.append(f"[{nid}] {ct}: missing required input '{name}'")
        lines.append(f"  [{nid:>2}] {ct} ({d['api']}, {d['file']}): " + "; ".join(notes))
    return errors, lines


def main(argv):
    if "--models" in argv:
        for label, ms in (("768p", MODELS_768P), ("2K (unofficial)", MODELS_2K)):
            print(f"# {label}")
            for folder, repo, path in ms:
                print(f"hf download {repo} {path}   -> ComfyUI/models/{folder}/{fname((folder, repo, path))}")
        return 0
    comfy_dir = None
    if "--validate" in argv:
        i = argv.index("--validate")
        comfy_dir = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    out = argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows")
    os.makedirs(out, exist_ok=True)
    defs = NodeDefs(comfy_dir) if comfy_dir else None
    rc = 0
    for name, fn in WORKFLOWS.items():
        g = fn()
        with open(os.path.join(out, name), "w") as f:
            json.dump(g, f, indent=1, ensure_ascii=False)
        print(f"wrote {os.path.join(out, name)} ({len(g)} nodes)")
        if defs:
            errors, lines = validate(g, defs)
            print("\n".join(lines))
            print(f"  -> {'OK' if not errors else 'FAILED'}: {len(errors)} error(s)")
            for e in errors:
                print("   ", e)
            rc |= bool(errors)
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv))
