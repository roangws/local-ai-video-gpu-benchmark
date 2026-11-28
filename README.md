# Local AI Video GPU Benchmark

**Which GPU should you buy to run open AI video models at home?** I rented five GPUs, ran five open video models with the same prompts and seeds, timed every clip, and compared it all with API prices. Then I bought one. This repo has every number, prompt, script and clip.

**Edition:** November 2026 (tested Nov 27-28, 2026) · **Author:** [Roan Weigert](https://roanweigert.com)

**📖 Full write-up:** [roanweigert.com: Local AI Video GPU Benchmark](https://roanweigert.com/2026/11/local-ai-video-gpu-benchmark-rtx-pro-4500-vs-rtx-5090/) · **▶ Watch all 52 clips:** [video gallery](https://roangws.github.io/local-ai-video-gpu-benchmark/)

![Local AI Video GPU Benchmark, minutes per 4K clip](charts/hero.png)

## Quick answer

| GPU | VRAM | Minutes per 4K clip* | 4K clips per 8 h | Price (new, Nov 28 2026) | Board power |
|---|---|---:|---:|---:|---:|
| NVIDIA B200 | 180 GB | 4.5-5.9 (speed reference**) | ~92 | server only | ~1,000 W |
| RTX PRO 6000 Blackwell | 96 GB | 8.3 | 57 | $15,249 | 600 W |
| RTX 5090 | 32 GB | 16.6 | 28 | $6,500 | 575 W |
| **RTX PRO 4500 Blackwell** (my pick) | 32 GB | **25.7** | **18** | **$3,900** | **200 W** |
| RTX A6000 | 48 GB | 31.3 | 15 | $6,099 | 300 W |
| RTX PRO 4000 Blackwell | 24 GB | out of memory | 0 | $2,200 | 145 W |

\* LTX-2.5, best quality, 3840×2176, 5 s, with sound. Full wall time, model load included.
\** The B200 ran on Modal in a separate app with other prompts. Use it as a speed reference.

- **Same video on every GPU.** Same model, seed and settings give practically the same clip. The GPU changes the wait.
- **RTX PRO 6000: 2.5-3.1× faster** than the RTX PRO 4500, depending on the model. **RTX 5090: 1.25-1.55× faster** (1.55× on LTX-2.5 4K).
- **Renting costs about the same per clip on every card:** $0.31-0.39 per 4K clip. Fast cards cost more per hour and finish sooner.
- **APIs cost more per clip at volume.** MiniMax H3 2K 8 s: $1.04 on the GMI API, $0.57 on a rented RTX PRO 4500, $0.048 in electricity on your own card.
- **32 GB is the floor for 4K.** LTX-2.5 4K runs out of memory on 24 GB. On 32 GB, 8-14 s 4K clips use a low-memory mode.
- **Plan 128 GB of system RAM or more.** MiniMax H3 with the full model peaked at 112-115 GB of RAM. A 62 GB machine failed.
- **Best purchase price per daily output:** RTX PRO 4500 ($217 per 4K clip per day), just ahead of the RTX 5090 ($232). The 5090 is faster per clip.

## How I got the data

| What | Where | Notes |
|---|---|---|
| RTX PRO 6000, RTX 5090, RTX PRO 4500, RTX A6000, RTX PRO 4000 | [RunPod](https://www.runpod.io/) rented pods | Same scripts and ComfyUI workflows on every card. Rent per hour = what I paid in Nov 2026. |
| NVIDIA B200 | [Modal](https://modal.com/) | A separate video app with other prompts. Speed reference. |
| API prices | [GMI Cloud](https://console.gmicloud.ai/) model catalog | List prices on Nov 28, 2026, before discounts. |
| Purchase prices | Retailer listings, new cards | Checked Nov 28, 2026. |

**How I measured:** full wall time for one clip, from start to finished file: model loading, sampling, decoding and writing. Peak GPU memory and peak system RAM per run. One run each. Every run, failed runs included, is in [`data/results.csv`](data/results.csv).

## Same prompt, different GPUs

![Same prompt on four GPUs: RTX PRO 6000, RTX 5090, RTX PRO 4500, RTX A6000](media/same-prompt-4-gpus.gif)

![Same prompt, four models: LTX-2.5 4K, MiniMax H3 2K, Wan 2.2 720p, HunyuanVideo 1.5 1080p](media/same-prompt-4-models.gif)

![San Francisco night text-to-video test on four GPUs](media/sf-night-4-gpus.gif)

These GIFs are small previews. **Full clips with sound play inline in the [video gallery](https://roangws.github.io/local-ai-video-gpu-benchmark/)** and in the [blog post](https://roanweigert.com/2026/11/local-ai-video-gpu-benchmark-rtx-pro-4500-vs-rtx-5090/). The MP4 files are in [`docs/media/`](docs/media/).

## Speed on every model

![Minutes per clip across five video models](charts/02-speed-all-models.png)

| Minutes per clip | PRO 6000 96 GB | RTX 5090 32 GB | PRO 4500 32 GB | A6000 48 GB |
|---|---:|---:|---:|---:|
| LTX-2.5 · 4K · 5 s · sound | 8.3 | 16.6 | 25.7 | 31.3 |
| MiniMax H3 · 768p · 8 s · speech | 7.75 | 14.45 | 19.5 | 24.85 |
| MiniMax H3 · 2K · 8 s · speech | 19.25 | 35.35 | 47.6 | – |
| Wan 2.2 A14B · 720p · 5 s | 24.45 | 45.85 | 68.3 | – |
| HunyuanVideo 1.5 · 1080p SR · 5 s | 42.4 | 84.6 | 105.4 | – |

– = untested on that card.

## What fits in GPU memory

![Which models and clip lengths fit on 24, 32, 48 and 96 GB](charts/06-memory-fit.png)

| Model and length | 24 GB (PRO 4000) | 32 GB (PRO 4500, 5090) | 48 GB (A6000) | 96 GB (PRO 6000) |
|---|---|---|---|---|
| LTX-2.5 4K 5 s | Fails | Works | Works | Works |
| LTX-2.5 4K 8 s | Fails | Low-memory 4K mode | Works | Works |
| LTX-2.5 4K 10 s+ | Fails | Low-memory mode + conv VAE | Standard mode | Works |
| LTX-2.5 4K 48 fps | Fails | Conv VAE | Works | Works |
| MiniMax H3 768p | Compressed model | Works, up to 15 s | Works | Works |
| MiniMax H3 2K | Compressed model | Up to ~8 s | Works | Works |
| Wan 2.2 720p | – | Works (CPU offload) | – | Works |
| HunyuanVideo 1080p | – | Works (CPU offload, tiled decode) | – | Works |

**FP8 and NVFP4 ran slower than BF16** on the RTX 5090 at 4K: 18.6 and 19.4 min vs 16.6 min.

## Money: API, rent or buy?

![Cost of one clip: GMI API vs rented vs owned RTX PRO 4500](charts/09-api-vs-local.png)

**API prices (GMI Cloud list prices, Nov 28 2026):**

| Model on the API | Settings | Price per clip | Per second |
|---|---|---:|---:|
| MiniMax H3 | 2K, 8 s | $1.04 | $0.13 |
| MiniMax H3 | 768p, 8 s | $0.64 | $0.08 |
| Veo 3.1 | 4K, 8 s, audio | $4.80 | $0.60 |
| Veo 3.1 Fast | 4K, 8 s, audio | $2.80 | $0.35 |
| Wan 2.7 i2v | 720p, 5 s | $0.50 | $0.10 |
| LTX-2 Pro | listed, offline on Nov 28 | – | from $0.06 |

**Same model, three ways (MiniMax H3 on an RTX PRO 4500):**

| Clip | API (GMI) | Rented PRO 4500 | Own PRO 4500 (power) | Break-even vs API | Days at 24/7 | Days at 8 h/day |
|---|---:|---:|---:|---:|---:|---:|
| H3 2K 8 s | $1.04 | $0.571 | $0.048 | 3,931 clips | 131 | 393 |
| H3 768p 8 s | $0.64 | $0.234 | $0.019 | 6,280 clips | 86 | 262 |

**Buy vs rent (LTX-2.5 4K 5 s):**

![Break-even: rent vs buy an RTX PRO 4500](charts/05-break-even.png)

| GPU | Rent per hour | Rent per 4K clip | Power per clip (GPU only) | Break-even vs rent | Days at 24/7 | Days at 8 h/day |
|---|---:|---:|---:|---:|---:|---:|
| RTX PRO 6000 | $2.34 | $0.324 | $0.025 | 51,000 clips | 295 | 895 |
| RTX 5090 | $1.39 | $0.385 | $0.048 | 19,288 clips | 224 | 689 |
| **RTX PRO 4500** | $0.72 | $0.308 | $0.026 | **13,830 clips** | 247 | 768 |
| RTX A6000 | $0.68 | $0.355 | $0.047 | 19,802 clips | 430 | 1,320 |

![Purchase price per 4K clip per 8-hour day](charts/03-price-vs-capacity.png)

Assumptions: electricity $0.30/kWh, GPU board power only (the rest of the PC adds more). Your own number:

```
break-even clips = hardware price / (API or cloud price per clip - electricity per clip)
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

Estimate: one clip per GPU, independent workers. More cards give more clips per day; one big card gives the fastest single clip.

## Physical fit: cards on a motherboard

![Motherboard top view to scale with one and two RTX PRO 4500, two RTX 5090 FE and one 3.5-slot RTX 5090 partner card](charts/07-motherboard-fit.png)

| GPU | Board power | Slots | Size |
|---|---:|---:|---|
| RTX PRO 6000 Blackwell (Workstation) | 600 W | 2 | 5.4" × 12.0" |
| RTX 5090 (Founders Edition) | 575 W | 2 | 304 × 137 mm (partner cards often 3-3.5 slots) |
| RTX A6000 | 300 W | 2 | 4.4" × 10.5" |
| **RTX PRO 4500 Blackwell** | **200 W** | **2** | **4.4" × 10.5"** |
| RTX PRO 4000 Blackwell | 145 W | 1 | 4.4" × 9.5" |

Source: NVIDIA spec pages. Two RTX PRO 4500 cards use 400 W and sit in slots 1 and 3. Two RTX 5090 cards use 1,150 W of GPU power alone.

## The build I bought

See [HARDWARE.md](HARDWARE.md). Every number here is stock: zero overclock, zero tuning. I will update the numbers after the card arrives and I optimize it.

## What I tested

**Models:**
- LTX-2.5 (Lightricks): text to video, best quality, 4K 3840×2176, with sound. Limit runs: 8 s, 10 s, 20 s, 30 s, 48 fps, FP8, NVFP4.
- MiniMax H3 (community weights): image to video with speech, 768p and 2K.
- Wan 2.2 A14B: image to video, 720p, 40 steps, silent.
- HunyuanVideo 1.5: 720p, then 1080p super-resolution, silent.

**Tests:**
1. **Rogério** (image to video). A fictional cartoon man with an avocado head says one line. English 16:9 and Brazilian Portuguese 9:16. Same first frame for every model. Prompts: [`prompts/rogerio_en_16x9.txt`](prompts/rogerio_en_16x9.txt), [`prompts/rogerio_pt_9x16.txt`](prompts/rogerio_pt_9x16.txt). First and last frames are in [`prompts/`](prompts/).
2. **San Francisco night** (text to video). A person walks downtown after rain. Prompt: [`prompts/sf_night_t2v.txt`](prompts/sf_night_t2v.txt).

## Caveats

- Each number is one run. Expect a few percent of noise.
- The machines differ. The RTX PRO 6000 is the 600 W Server Edition (the Max-Q is 300 W). System RAM was different on each machine.
- Times include model loading from disk. A machine that keeps the model loaded makes the second clip faster.
- Rent, API and purchase prices change often. Prices here are from November 2026.
- On the 32 GB cards some runs used CPU offload or a low-memory mode. In a 4K crop check, the low-memory mode looked the same as the full mode.
- GPU prices went up a lot this year. I am still deciding if this was the best time to buy. I will keep posting updates.

## Repo layout

```
data/      results.csv/.json (every run), speed_summary, economics.json (prices, API, break-even), gpus.csv, memory_fit.csv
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

Code: MIT ([LICENSE](LICENSE)). Data, charts, prompts and videos: CC BY 4.0 ([LICENSE-DATA.md](LICENSE-DATA.md)). The clips come from third-party models with their own licenses: check them before commercial reuse.

## Cite

```
Roan Weigert. Local AI Video GPU Benchmark (Nov 2026 edition). https://github.com/roangws/local-ai-video-gpu-benchmark
```
