"""
Flask web server for video captioning on Jetson Nano.

Endpoints:
  /            – main page with video + captions
  /video_feed  – MJPEG stream
  /api/caption – JSON with latest caption + stats
  /api/config  – GET/POST captioning configuration
"""

import time
import threading
import json
from flask import Flask, Response, render_template, jsonify, request
from captioner import VideoCaptioner
from sampler import FrameSampler

# ── configuration defaults ─────────────────────────────────────────
DEFAULT_CONFIG = {
    "camera_id": 0,
    "resolution": [320, 240],  # Reduced for minimal load
    "sample_interval": 0.2,   # seconds between captions
    "device": "cuda",
    "use_fp16": True,         # FP16 on GPU — faster inference
    "max_length": 20,
    "num_beams": 1,           # greedy decoding — fastest
}

# ── globals ────────────────────────────────────────────────────────
config = dict(DEFAULT_CONFIG)
vc: VideoCaptioner | None = None
lock = threading.Lock()
app = Flask(__name__)


# ── helpers ────────────────────────────────────────────────────────
def build_vc():
    global vc
    if vc is not None:
        vc.release()
        vc = None  # Ensure clean release
    try:
        vc = VideoCaptioner(
            camera_id=config["camera_id"],
            resolution=tuple(config["resolution"]),
            sample_interval=config["sample_interval"],
            use_fp16=config["use_fp16"],
            max_length=config["max_length"],
            num_beams=config["num_beams"],
        )
        vc.open_camera()
    except Exception as e:
        print(f"[app] Error rebuilding VideoCaptioner: {e}")
        vc = None


_caption_running = False


def _run_caption_async(frame):
    """Run captioning in a background thread so the video stream is never blocked."""
    global _caption_running
    try:
        vc.update_caption(frame)
    except Exception as e:
        vc.last_caption = f"[error] {e}"
    finally:
        _caption_running = False


def generate_frames():
    """Yield MJPEG frames with caption overlay."""
    global _caption_running
    prev_time = time.time()

    while True:
        if vc is None:
            time.sleep(0.1)
            continue
        try:
            with lock:
                frame = vc.read_frame()
        except Exception:
            time.sleep(0.1)
            continue
        if frame is None:
            continue

        # Compute display FPS
        now = time.time()
        vc.fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Kick off captioning in the background — skip if already running
        if not _caption_running:
            _caption_running = True
            threading.Thread(target=_run_caption_async, args=(frame.copy(),), daemon=True).start()

        annotated = vc.draw_overlay(frame)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")


# ── routes ─────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/caption")
def api_caption():
    return jsonify({
        "caption": vc.last_caption if vc else "",
        "inference_ms": vc.last_inference_ms if vc else 0,
        "fps": vc.fps if vc else 0,
    })


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    global config
    if request.method == "POST":
        data = request.get_json(force=True)
        allowed = {"sample_interval", "max_length", "num_beams", "resolution", "use_fp16"}
        old_resolution = config.get("resolution")
        for k, v in data.items():
            if k in allowed:
                config[k] = v
        # If resolution changed, restart server to avoid camera issues
        #if config.get("resolution") != old_resolution:
            #import os
            #os._exit(0)  # Force restart (Flask will reload)
        # Rebuild with new settings
        try:
            if vc is not None:
                vc.sample_interval = config["sample_interval"]
                vc.captioner.max_length = config["max_length"]
                vc.captioner.num_beams = config["num_beams"]
                print(f"[config] interval={vc.sample_interval} max_length={vc.captioner.max_length} beams={vc.captioner.num_beams}")
                if config["resolution"] != old_resolution:
                    with lock:
                        vc._cap.release()
                        time.sleep(0.5)
                        vc.camera_id = config["camera_id"]
                        vc.resolution = tuple(config["resolution"])
                        vc._cap = cv2.VideoCapture(config["camera_id"])
                        vc._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config["resolution"][0])
                        vc._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config["resolution"][1])
                    print(f"[config] resolution={vc.resolution} camera={config['camera_id']}")
            return jsonify({"status": "ok", "config": config})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    return jsonify(config)


# need cv2 import for MJPEG encoding
import cv2


# ── main ───────────────────────────────────────────────────────────
def main():
    build_vc()
    if vc is None:
        print("[app] Failed to initialize VideoCaptioner, exiting")
        return
    # Warm up the model with a dummy frame so the first real request is fast
    print("[app] warming up captioning model …")
    dummy = vc.read_frame()
    if dummy is not None:
        vc.update_caption(dummy)
    print("[app] ready – starting web server on 0.0.0.0:5000")

    app.run(host="0.0.0.0", port=5000, threaded=True)


if __name__ == "__main__":
    main()
