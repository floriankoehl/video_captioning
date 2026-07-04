"""
Caption inference server — runs on the laptop (RTX 4070).
The Jetson Nano POSTs JPEG frames here and gets captions back.

POST /caption
  Body: multipart/form-data  field "frame" = JPEG bytes
        OR application/octet-stream = raw JPEG bytes
  Returns: {"caption": "...", "inference_ms": 123.4}

GET /health
  Returns: {"status": "ok", "model": "..."}
"""

import io
import time
import cv2
import numpy as np
from PIL import Image
import torch
from flask import Flask, request, jsonify
from transformers import Blip2Processor, Blip2ForConditionalGeneration

# ── config ────────────────────────────────────────────────────────────
MODEL_ID = "Salesforce/blip2-opt-2.7b"
USE_FP16 = True
MAX_NEW_TOKENS = 50
PORT = 5001

# ── model (lazy-loaded on first request) ─────────────────────────────
_processor = None
_model = None
_device = None
_dtype = None


def load_model():
    global _processor, _model, _device, _dtype
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _dtype = torch.float16 if USE_FP16 and _device == "cuda" else torch.float32

    print(f"[server] loading {MODEL_ID} on {_device} fp16={USE_FP16} …")
    _processor = Blip2Processor.from_pretrained(MODEL_ID)
    _model = Blip2ForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=_dtype, device_map="auto"
    )
    _model.eval()
    vram = torch.cuda.memory_allocated() / 1e6 if _device == "cuda" else 0
    print(f"[server] ready  (VRAM: {vram:.0f} MB)")


def get_model():
    if _model is None:
        load_model()
    return _processor, _model


# ── Flask app ─────────────────────────────────────────────────────────
app = Flask(__name__)


def decode_frame(data: bytes) -> Image.Image:
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


@app.route("/caption", methods=["POST"])
def caption():
    # Accept either multipart (field "frame") or raw body
    if request.content_type and request.content_type.startswith("multipart"):
        if "frame" not in request.files:
            return jsonify({"error": "missing 'frame' field"}), 400
        jpeg_bytes = request.files["frame"].read()
    else:
        jpeg_bytes = request.get_data()

    if not jpeg_bytes:
        return jsonify({"error": "empty body"}), 400

    prompt = request.args.get("prompt") or None

    try:
        image = decode_frame(jpeg_bytes)
    except Exception as e:
        return jsonify({"error": f"could not decode frame: {e}"}), 400

    processor, model = get_model()
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(_device, _dtype)

    t0 = time.time()
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    elapsed_ms = (time.time() - t0) * 1000

    # Skip prompt tokens when a prompt was given; otherwise decode everything
    if "input_ids" in inputs:
        generated = output_ids[0, inputs["input_ids"].shape[1]:]
    else:
        generated = output_ids[0]
    text = processor.decode(generated, skip_special_tokens=True).strip()

    return jsonify({"caption": text, "inference_ms": elapsed_ms})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": MODEL_ID})


if __name__ == "__main__":
    load_model()  # eager load so first request isn't slow
    print(f"[server] listening on 0.0.0.0:{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=False)  # threaded=False: one inference at a time
