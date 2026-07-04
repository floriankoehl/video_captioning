# Video Captioning — Distributed Setup

Real-time video captioning split across two devices:

- **Jetson Nano** — captures camera frames, runs the web UI
- **Laptop (RTX 4070)** — runs BLIP-2 inference, returns captions over the network

The Nano was too slow running the model locally (~8s per caption with ViT-GPT2). Offloading inference to the laptop brings this down to ~700–900ms while keeping the Nano as the camera and web server.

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
video-captioning/
├── README.md                  ← you are here
├── local/                     ← runs on the laptop
│   ├── requirements.txt
│   └── src/
│       └── server.py          ← BLIP-2 inference server
└── remote/                    ← runs on the Jetson Nano (SSHFS-mounted for editing)
    ├── requirements.txt
    └── src/
        ├── app.py             ← Flask web server + camera loop
        ├── captioner.py       ← RemoteCaptioner (HTTP) or local ViT-GPT2
        ├── sampler.py         ← time-based frame sampler
        └── templates/
            └── index.html     ← web UI
```

---

## Deployment

### 1. Laptop — Inference Server

**Requirements:** Python 3.12, CUDA-capable GPU (~5 GB VRAM for fp16)

```bash
cd local

# Create venv with Python 3.12 (3.14 not supported by PyTorch)
python3.12 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA (adjust cu121 to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Start the server:

```bash
python src/server.py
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
pip install flask opencv-python pillow
```

**Configure the laptop IP** — in `src/app.py`, find `DEFAULT_CONFIG` and set:
```python
"server_url": "http://<laptop-ip>:5001",
```
The laptop's IP is shown in the server startup output (e.g. `http://10.26.193.8:5001`).

**Start the app:**
```bash
cd ~/nano-caption
source venv/bin/activate
cd src && python app.py
```

You should see:
```
[app] warming up captioning model …
[captioner] a group of people sitting at a table (823ms)
[app] ready – starting web server on 0.0.0.0:5000
```

Open the web UI in a browser: `http://<nano-ip>:5000`

---

## Startup Order

Always start the **laptop server first**, then the Nano. The Nano does a warmup caption on boot — if the laptop server isn't up yet, the warmup will fail with a connection error.

```
1. Laptop:  python src/server.py
2. Nano:    python src/app.py
3. Browser: http://<nano-ip>:5000
```

---

## Switching Back to Local Inference (Nano-only)

To run ViT-GPT2 on the Nano without the laptop, set `server_url` to empty in `remote/src/app.py`:

```python
"server_url": "",
```

This falls back to the original `ImageCaptioner` (ViT-GPT2) running locally. Inference will be ~8s per frame instead of ~800ms.

---

## Configuration

The web UI exposes a few controls. You can also POST to `/api/config` on the Nano directly:

| Field | Default | Description |
|---|---|---|
| `sample_interval` | `1.0` | Seconds between caption requests |
| `resolution` | `[320, 240]` | Camera capture resolution |
| `server_url` | `"http://..."` | Laptop inference server URL |
| `prompt` | `""` | Optional prompt for BLIP-2 (e.g. `"Question: What is happening? Answer:"`) |

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'flask'` on the Nano**
The venv isn't activated. Run:
```bash
source ~/nano-caption/venv/bin/activate
```
Or call Python directly:
```bash
~/nano-caption/venv/bin/python src/app.py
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
