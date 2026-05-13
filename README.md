# NanoCaption 🎥

**Real-time video captioning on a $100 edge device — no cloud, no internet required.**

Built as a Data Science Capstone project at IMC University of Applied Sciences Krems (April 2026).  
**Team:** Maya Churkina · Artur Volkov · Florian Koehl  
**Supervisor:** Ruben Torrubiano

---

## What It Does

NanoCaption runs a Vision Transformer + GPT-2 language model entirely on an NVIDIA Jetson Nano, generating natural-language captions from a live camera feed in real time.

```
"a man standing in front of a computer screen"   ⏱ 7808ms · 📹 27.8 FPS
"a laptop computer sitting on top of a desk"      ⏱ 8218ms · 📹 31.2 FPS
"a woman in a black shirt is holding a cell phone" ⏱ 9940ms · 📹 31.1 FPS
```

---

## Results

| Metric | Value |
|--------|-------|
| Inference time per frame | 7–10 seconds |
| Video stream FPS | 27–31 FPS (background thread) |
| Hardware cost | ~$100 (Jetson Nano) |
| Model size (FP16) | ~900MB |
| Model size after INT8 quantization | ~225MB (4× reduction) |

> Video stream runs at full FPS regardless of inference time — captioning happens in a background thread so the stream never freezes.

---

## Architecture

```
📷 Camera (USB/CSI)
    ↓  OpenCV
⏱ sampler.py       — time-based frame skip (0.2s default)
    ↓
🧠 captioner.py    — ViT-GPT2 in FP16 on Jetson GPU (background thread)
    ↓
🌐 app.py          — Flask server · MJPEG stream · REST API
```

**Model:** [`nlpconnect/vit-gpt2-image-captioning`](https://huggingface.co/nlpconnect/vit-gpt2-image-captioning) (HuggingFace)

**Hardware:** NVIDIA Jetson Nano — 128-core Maxwell GPU · 4GB RAM

---

## Project Structure

```
src/
├── main.py          # CLI router — 4 modes: web / headless / benchmark / optimize
├── sampler.py       # FrameSampler — time-based frame skip
├── captioner.py     # AI core — ViT-GPT2 in FP16, background thread, FPS tracking
├── app.py           # Flask server — MJPEG stream · /api/caption · /api/config
├── benchmark.py     # Automated parameter sweep → CSV logs
└── optimizer.py     # INT8 quantization + ONNX export

models/              # Optimized model exports
logs/
└── benchmark_results.csv
```

---

## Getting Started

### Requirements

- NVIDIA Jetson Nano with JetPack installed
- Python 3.8+
- USB or CSI camera module

### Installation

```bash
git clone https://github.com/Artrvlk/nanocaption
cd nanocaption
pip install -r requirements.txt
```

### Running

```bash
# Web UI with live stream
python src/main.py --mode web

# Headless (no display)
python src/main.py --mode headless

# Benchmark parameter sweep
python src/main.py --mode benchmark

# Run optimizations (INT8 + ONNX)
python src/main.py --mode optimize
```

### Web UI

Once running, open your browser at `http://<jetson-ip>:5000`  
The UI shows the live MJPEG stream with inference time and FPS overlaid.

**REST API endpoints:**
- `GET /api/caption` — latest caption + inference time
- `GET /api/config` — current model configuration

---

## Benchmarking

`benchmark.py` sweeps key parameters and logs all results to `logs/benchmark_results.csv`:

| Parameter | Values tested |
|-----------|--------------|
| Resolution | 160×120 · 320×240 · 480×360 · 640×480 · 800×600 · 1280×720 |
| Beam count | 1 · 2 · 4 · 8 |
| Max token length | 10 · 20 · 30 · 40 · 50 |
| Precision | FP32 · FP16 |
| Sample interval | 0.5s · 1.0s · 2.0s · 5.0s |

**Key finding:** Resolution has surprisingly little effect on inference time — ViT internally resizes all inputs to 224×224. The fastest result was actually at 1280×720 (5961ms).

---

## Optimization

`optimizer.py` applies two techniques:

**INT8 Dynamic Quantization**
```python
torch.quantization.quantize_dynamic(model, ...)
```
- Applied to GPT-2 decoder Linear layers
- Model size: ~900MB → ~225MB (4× reduction)
- No retraining required

**ONNX Export**
```python
torch.onnx.export(model, dummy_input, 'model.onnx')
```
- Enables TensorRT acceleration on the Jetson GPU
- Cross-platform deployment without PyTorch dependency

---

## Known Limitations

| Issue | Cause |
|-------|-------|
| Repetition errors (`"a hat and a hat"`) | Greedy beam=1 decoding fixates on salient features — increase beam count |
| Wrong object labels at unusual angles | ViT-GPT2 trained on standard orientations |
| Shape confusion at low resolution | Similar shapes at 320×240 are visually indistinguishable |

---

## Tech Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `Flask` · `OpenCV` · `Linux` · `NVIDIA Jetson Nano`

---

## Use Cases

- ♿ **Accessibility** — wearable cameras that narrate the environment offline
- 🏭 **Industrial monitoring** — detect anomalies on factory floors
- 🔒 **Smart security** — generate searchable text logs from CCTV footage
- 🚗 **Autonomous vehicles** — interpret scenes entirely offline at the edge
- 🏥 **Healthcare** — monitor patient rooms and log activity automatically

---

*IMC University of Applied Sciences Krems · Data Science Capstone · 2026*
