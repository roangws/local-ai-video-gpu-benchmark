#!/usr/bin/env python3
"""Build ComfyUI API-format workflows for the benchmark.

Settings follow the official model defaults (max quality), not the
speed-reduced ComfyUI template defaults:
  Wan 2.2 T2V A14B : 1280x720, 81 frames @16 fps, 40 steps, shift 12,
                     CFG 4.0 (high-noise expert) / 3.0 (low-noise expert),
                     expert switch at sigma 0.875 (step 26 of 40), UniPC.
                     Source: Wan2.2 repo wan/configs/wan_t2v_A14B.py
  HunyuanVideo 1.5 : 720p T2V 1280x720, 121 frames @24 fps, 50 steps, shift 9,
                     CFG 6 (hyvideo/commons PIPELINE_CONFIGS['720p_t2v']),
                     then official 1080p SR: latent upsampler + 1080p_sr_distilled,
                     8 steps, shift 2, CFG 1, noise aug 0.7 (SR_PIPELINE_CONFIGS),
                     wired exactly like the ComfyUI official template SR group.
Frames are saved as PNG and encoded to MP4 with ffmpeg (encode.sh).
"""
import json, sys, os

PROMPT = ("A photorealistic cinematic tracking shot of a person walking through downtown "
          "San Francisco at night after rainfall. Natural human movement, realistic facial "
          "features, detailed clothing, physically accurate reflections, atmospheric lighting, "
          "shallow depth of field, and smooth professional camera movement. High-end cinema "
          "production quality, realistic textures, and strong temporal consistency.")
SEED = 42

# Official Wan default negative prompt (wan/configs/shared_config.py)
WAN_NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，"
           "JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，"
           "手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def wan(prefix="wan22", steps=40, split=26, shift=12.0, cfg_high=4.0, cfg_low=3.0,
        w=1280, h=720, frames=81, sampler="uni_pc", scheduler="simple", weight_dtype="default"):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_high_noise_14B_fp16.safetensors", "weight_dtype": weight_dtype}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_t2v_low_noise_14B_fp16.safetensors", "weight_dtype": weight_dtype}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp16.safetensors", "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["3", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": WAN_NEG, "clip": ["3", 0]}},
        "7": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}},
        "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},
        "9": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["2", 0], "shift": shift}},
        "10": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["8", 0], "add_noise": "enable", "noise_seed": SEED, "steps": steps, "cfg": cfg_high,
            "sampler_name": sampler, "scheduler": scheduler, "positive": ["5", 0], "negative": ["6", 0],
            "latent_image": ["7", 0], "start_at_step": 0, "end_at_step": split, "return_with_leftover_noise": "enable"}},
        "11": {"class_type": "KSamplerAdvanced", "inputs": {
            "model": ["9", 0], "add_noise": "disable", "noise_seed": SEED, "steps": steps, "cfg": cfg_low,
            "sampler_name": sampler, "scheduler": scheduler, "positive": ["5", 0], "negative": ["6", 0],
            "latent_image": ["10", 0], "start_at_step": split, "end_at_step": 10000, "return_with_leftover_noise": "disable"}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["4", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": f"{prefix}/frame"}},
    }


def hunyuan(prefix="hy15", steps=50, shift=9.0, cfg=6.0, w=1280, h=720, frames=121,
            sr=True, sr_steps=8, sr_split=4, sr_shift=2.0, noise_aug=0.7, weight_dtype="default",
            te="qwen_2.5_vl_7b.safetensors", save_720=True):
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "hunyuanvideo1.5_720p_t2v_fp16.safetensors", "weight_dtype": weight_dtype}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": te, "clip_name2": "byt5_small_glyphxl_fp16.safetensors", "type": "hunyuan_video_15", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "hunyuanvideo15_vae_fp16.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPT, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyHunyuanVideo15Latent", "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": shift}},
        "8": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0}},
        "9": {"class_type": "CFGGuider", "inputs": {"model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": cfg}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "12": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["9", 0], "sampler": ["11", 0], "sigmas": ["8", 0], "latent_image": ["6", 0]}},
    }
    if save_720 or not sr:
        g["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["3", 0]}}
        g["14"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": f"{prefix}_720p/frame"}}
    if sr:
        g.update({
            "20": {"class_type": "UNETLoader", "inputs": {"unet_name": "hunyuanvideo1.5_1080p_sr_distilled_fp16.safetensors", "weight_dtype": weight_dtype}},
            "21": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": "hunyuanvideo15_latent_upsampler_1080p.safetensors"}},
            "22": {"class_type": "HunyuanVideo15LatentUpscaleWithModel", "inputs": {"model": ["21", 0], "samples": ["12", 0], "upscale_method": "bilinear", "width": 1920, "height": 1080, "crop": "disabled"}},
            "23": {"class_type": "HunyuanVideo15SuperResolution", "inputs": {"positive": ["4", 0], "negative": ["5", 0], "latent": ["22", 0], "noise_augmentation": noise_aug}},
            "24": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["20", 0], "shift": sr_shift}},
            "25": {"class_type": "BasicScheduler", "inputs": {"model": ["20", 0], "scheduler": "simple", "steps": sr_steps, "denoise": 1.0}},
            "26": {"class_type": "SplitSigmas", "inputs": {"sigmas": ["25", 0], "step": sr_split}},
            "27": {"class_type": "CFGGuider", "inputs": {"model": ["24", 0], "positive": ["23", 0], "negative": ["23", 1], "cfg": 1.0}},
            "28": {"class_type": "RandomNoise", "inputs": {"noise_seed": SEED}},
            "29": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["28", 0], "guider": ["27", 0], "sampler": ["11", 0], "sigmas": ["26", 0], "latent_image": ["23", 2]}},
            "30": {"class_type": "DisableNoise", "inputs": {}},
            "31": {"class_type": "CFGGuider", "inputs": {"model": ["20", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": 1.0}},
            "32": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["30", 0], "guider": ["31", 0], "sampler": ["11", 0], "sigmas": ["26", 1], "latent_image": ["29", 0]}},
            "33": {"class_type": "VAEDecode", "inputs": {"samples": ["32", 0], "vae": ["3", 0]}},
            "34": {"class_type": "SaveImage", "inputs": {"images": ["33", 0], "filename_prefix": f"{prefix}_1080p/frame"}},
        })
    return g


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out, exist_ok=True)
    for name, g in [("wan22_t2v_a14b_720p.json", wan()), ("hunyuan15_720p_t2v_sr1080p.json", hunyuan())]:
        with open(os.path.join(out, name), "w") as f:
            json.dump(g, f, indent=1, ensure_ascii=False)
        print("wrote", name)
