# Nano Caption — Distributed Video Captioning

Real-time video captioning split across two devices:

- **Jetson Nano** — captures camera frames, runs the web UI
- **Laptop (RTX 4070)** — runs BLIP-2 inference, returns captions over the network

The Nano was too slow running the captioning model locally (~7–10s per caption with ViT-GPT2). Offloading inference to the laptop brings this down to ~700–900ms while keeping the Nano as the camera and web server. The Nano can still fall back to fully local, offline captioning (ViT-GPT2) if no laptop server is configured — see [Switching Back to Local Inference](#switching-back-to-local-inference-nano-only).

---

## Purpose

Nano Caption tests whether a live camera feed can be turned into natural-language descriptions (e.g. *"a man standing in front of a computer screen"*) on a low-cost edge device, and how far that can be pushed with a lightweight distributed architecture. Target use cases: accessibility tools, industrial monitoring/safety alerts, smart-security/searchable CCTV logs, healthcare monitoring, research/education. At current performance this is suited to monitoring and logging, not time-critical uses (autonomous driving, immediate fall detection).

---

## Architecture

```
Jetson Nano                          Laptop (RTX 4070)
─────────────────────────────        ──────────────────────────────
📷 USB Camera
    │ OpenCV
    ▼
⏱  FrameSampler (1s interval)
    │ JPEG frame
    ▼
🌐 app.py (Flask :5000)  ──POST /caption──▶  🖥  server.py (Flask :5001)
    │  ◀──{"caption": "..."}──────────────        │ BLIP-2 OPT-2.7B (fp16)
    ▼                                             │ ~700ms per frame
📺 Web UI + MJPEG stream                         └──────────────────────────
   http://<nano-ip>:5000
```

The Nano sends JPEG frames to the laptop via HTTP POST. The laptop runs BLIP-2 on the GPU and returns a JSON caption. The Nano displays it in the web UI and as an overlay on the video stream.

---

## Project Structure

```
video_captioning_github/
├── README.md                  ← you are here
├── requirements.txt           ← Nano-side dependencies
├── run_local_demo.sh          ← runs both roles on one machine (see Quick Start)
├── samples/
│   └── accuracy.csv           ← labeled dataset for the accuracy benchmark
├── laptop/                    ← runs on the laptop
│   ├── requirements.txt
│   └── server.py              ← BLIP-2 inference server
└── src/                       ← runs on the Jetson Nano
    ├── main.py                ← CLI entry point (web / headless mode)
    ├── app.py                 ← Flask web server + camera loop
    ├── captioner.py           ← RemoteCaptioner (HTTP) or local ViT-GPT2
    ├── sampler.py             ← time-based frame sampler
    ├── benchmark.py           ← standalone performance/accuracy benchmarking suite
    ├── optimizer.py           ← standalone INT8 quantization / pruning / ONNX export tools
    └── templates/
        └── index.html         ← web UI
```

---

## How It Works

### `captioner.py`
- **`ImageCaptioner`** — runs `nlpconnect/vit-gpt2-image-captioning` (ViT encoder + GPT-2 decoder) locally on the Nano. Lazy-loads the model on first use, supports FP16 on GPU.
- **`RemoteCaptioner`** — encodes each frame as JPEG and POSTs it to the laptop's `/caption` endpoint instead of running inference locally.
- **`VideoCaptioner`** — combines camera capture, frame sampling, and one of the two captioners above (chosen by whether `server_url` is set). Keeps the latest caption + FPS available for the web UI, and draws the caption overlay onto frames.

### `app.py` (Flask, Nano, port 5000)
| Route | Description |
|---|---|
| `GET /` | Main HTML page |
| `GET /video_feed` | Live MJPEG stream with caption overlay |
| `GET /api/caption` | Latest caption + inference time + FPS (JSON) |
| `GET/POST /api/config` | Read or update captioning configuration |

Captioning runs in a background thread so the video stream is never blocked by inference.

### `server.py` (Flask, laptop, port 5001)
| Route | Description |
|---|---|
| `POST /caption` | Accepts a JPEG frame (multipart field `frame` or raw body), returns `{"caption": ..., "inference_ms": ...}` |
| `GET /health` | `{"status": "ok", "model": ...}` |

### `sampler.py`
`FrameSampler` is a simple time-based gate (`should_sample()`) that limits how often frames are sent for captioning, so the camera loop itself never blocks on inference.

---

## Quick Start — Single-Machine Demo

For testing or grading without a physical Jetson Nano, `run_local_demo.sh` runs both roles on one machine: it starts `laptop/server.py` (BLIP-2 inference) and `src/main.py` (camera + web UI) as two local processes, using this machine's own GPU and webcam in place of the Nano's.

**One-time setup** (creates a single venv with everything both sides need):
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt -r laptop/requirements.txt
```

**Run it:**
```bash
./run_local_demo.sh
```
This waits for the inference server to become healthy, then starts the web app and prints `http://localhost:5000` to open in your browser. Press `Ctrl+C` to stop both processes. The first run downloads ~10GB of BLIP-2 weights, so it can take a while.

This is a convenience path for running everything on one machine — the real target deployment (Nano + laptop over the network) is documented next, in [Deployment](#deployment).

---

## Deployment

### 1. Laptop — Inference Server

**Requirements:** Python 3.12, CUDA-capable GPU (~5 GB VRAM for fp16)

```bash
cd laptop

# Create venv with Python 3.12 (3.14 not supported by PyTorch)
python3.12 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA (adjust cu121 to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Start the server:

```bash
python server.py
```

First run downloads ~10 GB of BLIP-2 weights to `~/.cache/huggingface/`. Subsequent starts load from cache in ~10 seconds.

You should see:
```
[server] loading Salesforce/blip2-opt-2.7b on cuda fp16=True …
[server] ready  (VRAM: 7200 MB)
[server] listening on 0.0.0.0:5001
```

**Verify it works:**
```bash
curl -X POST http://localhost:5001/caption \
     --data-binary @/path/to/image.jpg \
     -H "Content-Type: application/octet-stream"
# → {"caption": "a group of people sitting at a table", "inference_ms": 712.3}
```

---

### 2. Jetson Nano — Camera + Web UI

SSH into the Nano:
```bash
ssh root1@<nano-ip>
```

**First-time setup:**
```bash
cd ~/nano-caption
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Start the app**, pointing it at the laptop's IP (shown in the server startup output, e.g. `http://10.26.193.8:5001`):
```bash
cd ~/nano-caption/src
python main.py --server-url http://<laptop-ip>:5001
```

You should see:
```
[app] warming up captioning model …
[captioner] a group of people sitting at a table (823ms)
[app] ready – starting web server on 0.0.0.0:5000
```

Open the web UI in a browser: `http://<nano-ip>:5000`

---

## Usage / Operating Modes

`main.py` is the CLI entry point for the Nano side:

```bash
python main.py                # launch Flask web server (default), see http://<nano-ip>:5000
python main.py --headless     # terminal-only captioning loop, no web UI
```

CLI flags (apply to both modes): `--camera` (default `0`), `--width`/`--height` (default `640x480`), `--interval` (seconds between captions, default `2.0`), `--beams` (beam search width, default `3`), `--max-length` (max caption tokens, default `30`), `--fp32` (force FP32 instead of FP16).

Web mode only: `--server-url` (offload captioning to a laptop server instead of running ViT-GPT2 locally, e.g. `--server-url http://<laptop-ip>:5001`) and `--prompt` (optional prompt forwarded to the remote server). Headless mode always runs ViT-GPT2 locally.

`benchmark.py` and `optimizer.py` are standalone scripts — run them directly, they are not subcommands of `main.py`:

```bash
python benchmark.py --resolution      # or --beams / --max-length / --precision / --sample-rate / --accuracy / (no flag = all)
python optimizer.py --quantize        # or --export-onnx / --prune 0.3 / --compare
```

---

## Configuration

The web UI exposes a few controls. You can also POST to `/api/config` on the Nano directly. Defaults come from `DEFAULT_CONFIG` in `app.py`:

| Field | Default | Description |
|---|---|---|
| `camera_id` | `0` | Camera device index |
| `resolution` | `[320, 240]` | Camera capture resolution |
| `sample_interval` | `0.2` | Seconds between caption requests |
| `use_fp16` | `true` | FP16 precision (local ViT-GPT2 only) |
| `max_length` | `20` | Max caption token length (local ViT-GPT2 only) |
| `num_beams` | `1` | Beam search width (local ViT-GPT2 only) |
| `server_url` | `""` | Laptop inference server URL, e.g. `"http://<laptop-ip>:5001"`. Empty = run ViT-GPT2 locally on the Nano |
| `prompt` | `""` | Optional prompt for BLIP-2, e.g. `"Question: What is happening? Answer:"` |

---

## Startup Order

Always start the **laptop server first**, then the Nano. The Nano does a warmup caption on boot — if the laptop server isn't up yet, the warmup will fail with a connection error.

```
1. Laptop:  python server.py
2. Nano:    python main.py
3. Browser: http://<nano-ip>:5000
```

---

## Switching Back to Local Inference (Nano-only)

Just omit `--server-url` (it defaults to `""`):

```bash
python main.py
```

This falls back to `ImageCaptioner` (ViT-GPT2) running locally, fully offline. Inference will be ~7–10s per frame instead of ~700–900ms.

---

## Benchmarking

`benchmark.py` (standalone, run from `src/`) measures how key parameters affect speed and quality, writing CSVs to `../logs/`:

| Sweep | Flag | What it measures |
|---|---|---|
| Resolution | `--resolution` | Inference time at 160×120 up to 1280×720. Resolution has little effect — the model internally resizes every input to 224×224 |
| Beam search | `--beams` | Speed/quality tradeoff for beam widths 1–8 |
| Max length | `--max-length` | Effect of max caption token length on latency |
| Precision | `--precision` | FP32 vs FP16 inference time |
| Sample rate | `--sample-rate` | Effective captions/sec at different sampling intervals (0.5s–5s) — throughput is capped by model inference speed, not the camera pipeline |
| Accuracy | `--accuracy` | Caption quality (token F1, Jaccard, string similarity) against a labeled dataset (`samples/accuracy.csv` by default; CSV or JSON, configurable via `--accuracy-dataset`) |

Run with no flags to execute all sweeps.

---

## Model Optimization

`optimizer.py` (standalone, run from `src/`) applies optimization techniques to the local ViT-GPT2 model, saving artifacts to `../models/`:

| Technique | Flag | Notes |
|---|---|---|
| Dynamic INT8 quantization | `--quantize` | Quantizes GPT-2 decoder `Linear` layers to INT8. ~4x size reduction (~900MB → ~225MB), no retraining, no observable quality loss |
| Pruning | `--prune AMOUNT` | L1 unstructured pruning of decoder `Linear` layers (e.g. `--prune 0.3` = 30% sparsity) |
| ONNX export | `--export-onnx` | Exports the ViT encoder to ONNX as a stepping stone toward TensorRT acceleration on Jetson hardware (the GPT-2 decoder is autoregressive and harder to export fully) |
| Compare | `--compare` | Benchmarks original (fp32/fp16) vs quantized vs pruned variants side by side |

---

## Known Limitations

- Repetition errors (e.g. "a man wearing a hat and a hat")
- Incorrect object labels from unusual camera angles; occasional shape confusion (e.g. wallet vs. phone)
- No temporal awareness — each frame is captioned independently, not as part of an action sequence
- Greedy decoding (`num_beams=1` by default) trades caption quality for speed

Possible directions: TensorRT acceleration, objective caption-quality metrics (BLEU/CIDEr) beyond the token-overlap scores in `benchmark.py`, wider beam search, domain-specific fine-tuning, temporal/video-native models.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Nano vision-language model | ViT-GPT2 (`nlpconnect/vit-gpt2-image-captioning`) |
| Laptop vision-language model | BLIP-2 (`Salesforce/blip2-opt-2.7b`) |
| Framework | PyTorch 2.0+, Hugging Face Transformers 4.30+ (4.37+ on laptop) |
| Computer vision | OpenCV |
| Web server | Flask 3.0+ |
| Precision | FP16 on GPU / FP32 on CPU |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'flask'` on the Nano**
The venv isn't activated. Run:
```bash
source ~/nano-caption/venv/bin/activate
```
Or call Python directly:
```bash
~/nano-caption/venv/bin/python src/main.py
```

**`ERROR: Could not find a version that satisfies the requirement torch`**
Python 3.14 is not supported. Create the venv with Python 3.12:
```bash
python3.12 -m venv .venv
```

**Caption says "warming up…" and never updates**
Check that the laptop server is reachable from the Nano:
```bash
curl http://<laptop-ip>:5001/health
# → {"status": "ok", "model": "Salesforce/blip2-opt-2.7b"}
```
If it times out, check your firewall: `sudo ufw allow 5001` on the laptop.

**Camera not opening on the Nano**
```bash
ls /dev/video*   # should show /dev/video0
python3 -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"
```

---

## Hardware

| Device | Role | Key specs |
|---|---|---|
| NVIDIA Jetson Nano | Camera + web server | 128-core Maxwell GPU, 4 GB RAM |
| Laptop (Legion 5) | Inference server | RTX 4070 8 GB, Arch Linux |

---

*IMC University of Applied Sciences Krems · Data Science Capstone · 2026*
*Team: Maya Churkina · Artur Volkov · Florian Koehl · Supervisor: Tingting Yuan*
