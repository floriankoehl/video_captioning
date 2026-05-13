# Nano Caption – Project Overview

## 🎯 Project Purpose

**Nano Caption** is a lightweight, real-time video captioning system designed for deployment on NVIDIA Jetson Nano devices. It captures video frames from a camera and generates descriptive captions in real-time using a Vision-Language AI model (ViT-GPT2).

**Key Focus**: Performance optimization and minimal resource footprint for edge AI deployment.

---

## 📊 Project Structure

```
nano-caption/
├── requirements.txt          # Python dependencies
├── logs/                      # Benchmark/optimization logs
├── models/                    # Exported & quantized models
├── samples/                   # Test images/video samples
└── src/                       # Main application code
    ├── main.py               # CLI entry point (router)
    ├── app.py                # Flask web server
    ├── captioner.py          # AI model & captioning logic
    ├── sampler.py            # Frame sampling utility
    ├── benchmark.py          # Performance benchmarks
    ├── optimizer.py          # Model optimization tools
    └── templates/
        └── index.html        # Web UI (live stream + controls)
```

---

## 🔧 Core Components

### 1. **Main Entry Point** (`main.py`)
- **Router** between different execution modes
- Configurable parameters via CLI arguments
- Three operating modes:
  - **Web Mode** (default): Launch Flask web server
  - **Headless Mode**: Terminal-only captioning loop
  - **Benchmark Mode**: Performance profiling
  - **Optimize Mode**: Model optimization tools

**Key Parameters**:
- `--camera`: Camera device ID (default: 0)
- `--width/height`: Resolution (default: 640×480)
- `--interval`: Sampling interval in seconds
- `--beams`: Beam search width for decoding
- `--max-length`: Max caption token length
- `--fp32`: Force FP32 precision (default: FP16 on GPU)

---

### 2. **Image Captioner** (`captioner.py`)
**ImageCaptioner Class**:
- Uses **ViT-GPT2** model (`nlpconnect/vit-gpt2-image-captioning`)
- Lazy-loads model on first use
- Supports FP16 quantization for speed on GPU
- Returns caption + inference time

**VideoCaptioner Class**:
- Wraps `ImageCaptioner` with camera integration
- Manages frame capture & streaming
- Tracks FPS and last caption for UI

---

### 3. **Frame Sampler** (`sampler.py`)
- Simple time-based frame sampling
- Prevents CPU overload by skipping frames
- Configurable sampling interval (default: 1 second)

---

### 4. **Web Server** (`app.py`)
**Flask-based REST API** with real-time MJPEG streaming

**Routes**:
- `GET /` → Main HTML page
- `GET /video_feed` → Live MJPEG stream with caption overlays
- `GET /api/caption` → Latest caption + stats (JSON)
- `GET/POST /api/config` → Captioning configuration

**Key Features**:
- Asynchronous captioning (background thread)
- FPS computation
- Real-time caption overlay on frames
- Live parameter adjustment

---

### 5. **Web UI** (`templates/index.html`)
**Dark-themed, responsive interface**:
- Live video stream display
- Real-time caption display
- Performance stats (inference time, FPS)
- Interactive controls:
  - Sample interval adjuster
  - Max caption length slider
  - Beam search width selector
  - Resolution selector (320×240, 640×480, 1280×720)

---

### 6. **Benchmarking** (`benchmark.py`)
**Performance analysis suite**:
- Resolution sweep (160×120 → 1280×720)
- Beam search impact analysis
- Sample rate analysis
- CSV output for metrics tracking
- Reports inference time + memory usage

---

### 7. **Model Optimizer** (`optimizer.py`)
**Grade A optimization techniques**:
- **Dynamic quantization** (INT8) for decoder (GPT-2)
- **ONNX export** support
- **Model comparison** tool
- Size reduction & speed metrics
- Exports optimized models to `models/` directory

---

## 🚀 Operating Modes

### Mode 1: Web Server (Default)
```bash
python src/main.py
```
Launches Flask web UI at `http://localhost:5000`
- Live video stream
- Interactive controls
- REST API for integration

### Mode 2: Headless (Terminal-Only)
```bash
python src/main.py --headless
```
Caption pipeline without web UI
- Direct console output
- Lightweight for resource-constrained environments

### Mode 3: Benchmark
```bash
python src/main.py --benchmark
```
Runs comprehensive performance analysis
- Tests multiple resolutions
- Analyzes beam search impact
- Exports CSV logs

### Mode 4: Optimize
```bash
python src/main.py --optimize
```
Generates optimized model variants
- INT8 quantized version
- ONNX export
- Performance comparisons

---

## 💾 Technology Stack

| Layer | Technology |
|-------|-----------|
| **Vision Model** | ViT (Vision Transformer) |
| **Language Model** | GPT-2 (decoder) |
| **Framework** | PyTorch 2.0+ |
| **Transformers** | Hugging Face 4.30+ |
| **Computer Vision** | OpenCV 4.8+ |
| **Image Processing** | Pillow 9.0+ |
| **Web Server** | Flask 3.0+ |
| **Numerical Computing** | NumPy |
| **Target Device** | NVIDIA Jetson Nano |
| **Precision** | FP16 (GPU) / FP32 (CPU) |

---

## ⚙️ Default Configuration

```python
{
    "camera_id": 0,
    "resolution": [320, 240],        # Minimal load
    "sample_interval": 0.2,          # seconds
    "device": "cuda",                # GPU if available
    "use_fp16": True,                # FP16 for speed
    "max_length": 20,                # tokens
    "num_beams": 1,                  # greedy decoding
}
```

---

## 🎯 Key Features

✅ **Real-time captioning** at edge device
✅ **Multiple deployment modes** (web, headless, benchmark)
✅ **Performance optimization** tools included
✅ **FP16 quantization** for GPU acceleration
✅ **Interactive web UI** with live parameter adjustment
✅ **Asynchronous processing** (non-blocking video stream)
✅ **Model export options** (PyTorch, ONNX, INT8)
✅ **Comprehensive benchmarking** suite
✅ **Configurable inference parameters**
✅ **Frame sampling** to prevent CPU overload

---

## 🔍 Data Flow (Web Mode)

```
Camera Input
    ↓
Frame Capture (VideoCaptioner)
    ↓
Frame Sampling (FrameSampler: every N seconds)
    ↓
[Async Thread] Image Captioning (ViT-GPT2)
    ↓
Caption Storage + Stats Update
    ↓
Live Stream Output (MJPEG)
    ↓
Web UI Display + REST API
```

---

## 📈 Performance Optimization Strategies

1. **Resolution Tuning**: Lower resolution = faster inference
2. **Beam Search**: Reduced beam width (1 = greedy) = faster decoding
3. **FP16 Quantization**: ~2x speedup on GPU
4. **Dynamic Quantization (INT8)**: Model size reduction, CPU optimization
5. **Frame Sampling**: Skip frames to reduce processing load
6. **Asynchronous Captioning**: Prevent video stream blocking
7. **ONNX Export**: Cross-platform optimization

---

## 🛠️ Development Workflow

1. **Baseline Testing**: Run benchmarks on hardware
2. **Model Experimentation**: Test different quantization strategies
3. **Parameter Tuning**: Optimize resolution, beam width, sampling
4. **Deployment**: Export optimized model + configure web server
5. **Monitoring**: Track inference time + FPS in production

---

## 📝 Summary

Nano Caption is a complete, production-ready video captioning system featuring:
- **Modular architecture** (easy to extend/customize)
- **Multiple deployment modes** (flexibility)
- **Built-in optimization tools** (performance focus)
- **Interactive web interface** (user-friendly)
- **Edge-first design** (Jetson Nano target)

**All components work together** to provide real-time, resource-efficient AI vision at the edge.
