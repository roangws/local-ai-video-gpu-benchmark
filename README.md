# Local AI Video GPU Benchmark

**Which GPU should you buy to run open AI video models at home?** I rented five GPUs, ran five open video models with the same prompts and seeds, and timed every clip. Then I bought one. This repo has every number, prompt, script and clip.

**Edition:** November 2026 (tested Nov 27-28, 2026) · **Author:** [Roan Weigert](https://roanweigert.com) · **Watch all 52 clips:** [video gallery](https://roangws.github.io/local-ai-video-gpu-benchmark/)

![Local AI Video GPU Benchmark, minutes per 4K clip](charts/hero.png)

## Quick answer

| GPU | VRAM | Minutes per 4K clip* | 4K clips per 8 h | Price (new, Nov 28 2026) | Board power |
|---|---|---:|---:|---:|---:|
| NVIDIA B200 | 180 GB | 4.5-5.9 (speed reference only**) | ~92 | n/a (server) | ~1,000 W |
| RTX PRO 6000 Blackwell | 96 GB | 8.3 | 57 | $15,249 | 600 W |
| RTX 5090 | 32 GB | 16.6 | 28 | $6,500 | 575 W |
| **RTX PRO 4500 Blackwell** (my pick) | 32 GB | **25.7** | **18** | **$3,900** | **200 W** |
| RTX A6000 | 48 GB | 31.3 | 15 | $6,099 | 300 W |
| RTX PRO 4000 Blackwell | 24 GB | fails (out of memory) | 0 | $2,200 | 145 W |

\* LTX-2.5, best quality, 3840×2176, 5 s, with sound. Full wall time, including model load.
\** The B200 ran in a separate setup with other prompts. Use it as a speed reference, not a direct comparison.

- **Same video on every GPU.** Same model, seed and settings give practically the same clip. The GPU changes only the wait.
- **RTX PRO 6000: 2.5-3.1× faster** than the RTX PRO 4500, depending on the model. **RTX 5090: 1.25-1.55× faster** (1.55× on LTX-2.5 4K).
- **Renting costs about the same per clip on every card:** $0.31-0.39 per 4K clip. Fast cards cost more per hour and finish sooner.
- **24 GB is too small for 4K.** 32 GB works; 8-14 s 4K clips need a low-memory mode.
- **System RAM matters.** MiniMax H3 with the full model peaked at 112-115 GB of RAM. 62 GB failed. Get 128 GB or more.
- **Best purchase price per daily output:** RTX PRO 4500 ($217 per 4K clip per day), just ahead of the RTX 5090 ($232). The 5090 is faster per clip.

## Same prompt, different GPUs

![Same prompt on four GPUs: RTX PRO 6000, RTX 5090, RTX PRO 4500, RTX A6000](media/same-prompt-4-gpus.gif)

![Same prompt, four models: LTX-2.5 4K, MiniMax H3 2K, Wan 2.2 720p, HunyuanVideo 1.5 1080p](media/same-prompt-4-models.gif)

![San Francisco night text-to-video test on four GPUs](media/sf-night-4-gpus.gif)

The GIFs are small previews. **Full clips with sound play inline in the [video gallery](https://roangws.github.io/local-ai-video-gpu-benchmark/).** The MP4 files are in [`docs/media/`](docs/media/).

## Speed on every model

![Minutes per clip across five video models](charts/02-speed-all-models.png)

| Scenario (minutes per clip) | PRO 6000 96 GB | RTX 5090 32 GB | PRO 4500 32 GB | A6000 48 GB |
|---|---:|---:|---:|---:|
| LTX-2.5 · 4K · 5 s · sound | 8.3 | 16.6 | 25.7 | 31.3 |
| MiniMax H3 · 768p · 8 s · speech | 7.75 | 14.45 | 19.5 | 24.85 |
| MiniMax H3 · 2K · 8 s · speech | 19.25 | 35.35 | 47.6 | |
| Wan 2.2 A14B · 720p · 5 s | 24.45 | 45.85 | 68.3 | |
| HunyuanVideo 1.5 · 1080p SR · 5 s | 42.4 | 84.6 | 105.4 | |

Empty cell = not tested on that card. Every single run, including the failed ones, is in [`data/results.csv`](data/results.csv).

## What fits in GPU memory

![Which models and clip lengths fit on 24, 32, 48 and 96 GB](charts/06-memory-fit.png)

- **24 GB (RTX PRO 4000):** LTX-2.5 4K fails, even with disk offload. MiniMax H3 works only with a compressed model.
- **32 GB (RTX PRO 4500, RTX 5090):** LTX-2.5 4K 5 s works as-is. 8 s needs the low-memory 4K mode. 10-14 s and 48 fps also need the conv VAE. MiniMax H3 768p works up to 15 s; 2K up to about 8 s.
- **48 GB (RTX A6000):** everything we tried at 4K works, but it is the slowest card that finishes.
- **96 GB (RTX PRO 6000):** everything works, no tricks.
- **FP8 and NVFP4 were slower than BF16** on the RTX 5090 at 4K: 18.6 and 19.4 min vs 16.6 min.

## Money: buy or rent?

![Purchase price per 4K clip per 8-hour day](charts/03-price-vs-capacity.png)

![Cost of one 4K clip: rent vs electricity](charts/08-cost-per-clip.png)

![Break-even: rent vs buy an RTX PRO 4500](charts/05-break-even.png)

| GPU | Rent per hour | Rent per 4K clip | Power per clip (GPU only) | Break-even vs rent | Days at 24/7 | Days at 8 h/day |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | $2.34 | $0.324 | $0.025 | 51,000 clips | 295 | 895 |
| RTX 5090 | $1.39 | $0.385 | $0.048 | 19,288 clips | 224 | 689 |
| **RTX PRO 4500** | $0.72 | $0.308 | $0.026 | **13,830 clips** | 247 | 768 |
| RTX A6000 | $0.68 | $0.355 | $0.047 | 19,802 clips | 430 | 1,320 |

Assumptions: cloud rent paid in November 2026, electricity $0.30/kWh, GPU board power only (the rest of the PC is not included). Your own number:

```
break-even clips = hardware price / (cloud or API price per clip - electricity per clip)
```

### More cards or one big card?

![GPU cost vs 4K clips per 8 hours for multi-GPU setups](charts/04-scaling-configs.png)

| Setup | GPU cost | 4K clips per 8 h |
|---|---:|---:|
| 1× RTX PRO 4500 | $3,900 | 18 |
| 1× RTX 5090 | $6,500 | 28 |
| 2× RTX PRO 4500 | $7,800 | 36 |
| 2× RTX 5090 | $13,000 | 56 |
| 1× RTX PRO 6000 | $15,249 | 57 |
| 4× RTX PRO 4500 | $15,600 | 72 |

Estimate: one clip per GPU, independent workers, no multi-GPU splitting of one clip. More cards give more clips per day, not a faster single clip.

## Card size and power

![Card length and board power for each GPU](charts/07-gpu-size-power.png)

| GPU | Board power | Slots | Size |
|---|---:|---:|---|
| RTX PRO 6000 Blackwell (Workstation) | 600 W | 2 | 5.4" × 12.0" |
| RTX 5090 (Founders Edition) | 575 W | 2 | 304 × 137 mm (partner cards often 3+ slots) |
| RTX A6000 | 300 W | 2 | 4.4" × 10.5" |
| **RTX PRO 4500 Blackwell** | **200 W** | **2** | **4.4" × 10.5"** |
| RTX PRO 4000 Blackwell | 145 W | 1 | 4.4" × 9.5" |

Source: NVIDIA spec pages. At 200 W and two slots, a second RTX PRO 4500 later fits in a normal workstation and power supply. Two RTX 5090s need about 1,150 W for the GPUs alone.

## The build I bought

See [HARDWARE.md](HARDWARE.md). Everything in this benchmark is stock: no overclock and no tuning yet. I will update the numbers when the card arrives and I optimize it.

## What I tested

**GPUs (rented, Nov 2026):** RTX PRO 6000 Blackwell 96 GB (Server Edition, 600 W), RTX 5090 32 GB, RTX PRO 4500 Blackwell 32 GB, RTX A6000 48 GB, RTX PRO 4000 Blackwell 24 GB. The B200 numbers come from a separate setup and are a speed reference only.

**Models:**
- LTX-2.5 (Lightricks): text to video, best quality, 4K 3840×2176, with sound. Limit runs: 8 s, 10 s, 20 s, 30 s, 48 fps, FP8, NVFP4.
- MiniMax H3 (community weights): image to video with speech, 768p and 2K.
- Wan 2.2 A14B: image to video, 720p, 40 steps, no sound.
- HunyuanVideo 1.5: 720p then 1080p super-resolution, no sound.

**Tests:**
1. **Rogério** (image to video). A fictional cartoon character with an avocado head says one line. English 16:9 and Brazilian Portuguese 9:16. Same first frame for every model. Prompts: [`prompts/rogerio_en_16x9.txt`](prompts/rogerio_en_16x9.txt), [`prompts/rogerio_pt_9x16.txt`](prompts/rogerio_pt_9x16.txt). First and last frames are in [`prompts/`](prompts/).
2. **San Francisco night** (text to video). A person walks downtown after rain. Prompt: [`prompts/sf_night_t2v.txt`](prompts/sf_night_t2v.txt).

**How I measured:** full wall time for one clip, from start to finished file: model loading, sampling, decoding and writing. Peak GPU memory and peak system RAM per run. One run each.

## Caveats

- Each number is one run. Expect a few percent of noise.
- The machines were not identical. The RTX PRO 6000 is the 600 W Server Edition, not the 300 W Max-Q. System RAM was different on each machine.
- Times include model loading from disk. A machine that keeps the model loaded makes the second clip faster.
- Rent and purchase prices change often. Prices here are from November 2026, new cards only.
- On the 32 GB cards some runs used CPU offload or a low-memory mode. In a 4K crop check, the low-memory mode looked the same as the full mode.
- GPU prices went up a lot this year. I am still not 100% sure this was the best time to buy. I will keep posting updates.

## Repo layout

```
data/      results.csv/.json (every run), speed_summary, economics.json, gpus.csv, memory_fit.csv
prompts/   full prompts + first/last frames
charts/    PNG charts used here and in the blog post
media/     GIF previews
docs/      video gallery (GitHub Pages): index.html, clips.json, media/*.mp4
scripts/   ComfyUI workflows and the run scripts used for the tests
```

## Use the data

```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/roangws/local-ai-video-gpu-benchmark/main/data/results.csv")
print(df[df.status == "ok"].groupby(["gpu", "settings"]).minutes.min())
```

## License

Code: MIT ([LICENSE](LICENSE)). Data, charts, prompts and videos: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). The clips come from third-party models with their own licenses; check them before commercial reuse.

## Cite

```
Roan Weigert. Local AI Video GPU Benchmark (Nov 2026 edition). https://github.com/roangws/local-ai-video-gpu-benchmark
```
