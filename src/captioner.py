"""
Image captioning module for Jetson Nano.

Two backends:
  - RemoteCaptioner: POSTs frames to a laptop inference server (BLIP-2)
  - ImageCaptioner:  runs ViT-GPT2 locally on the Nano (fallback)

Set server_url in app.py config to choose which one is used.
"""

import time
import cv2
import numpy as np
from PIL import Image


class ImageCaptioner:
    """Local captioner using ViT-GPT2 — runs on the Nano GPU."""

    MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"

    def __init__(self, device="cpu", use_fp16=False, max_length=30, num_beams=3):
        self.device = device
        self.use_fp16 = use_fp16
        self.max_length = max_length
        self.num_beams = num_beams
        self._model = None
        self._processor = None
        self._tokenizer = None

    def _load(self):
        import torch
        from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

        self.device = "cuda" if self.device == "cuda" and torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.use_fp16 and self.device == "cuda" else torch.float32

        print(f"[captioner] loading ViT-GPT2 on {self.device} (fp16={self.use_fp16}) …")

        self._processor = ViTImageProcessor.from_pretrained(self.MODEL_ID)
        self._tokenizer = AutoTokenizer.from_pretrained(self.MODEL_ID)
        self._model = VisionEncoderDecoderModel.from_pretrained(
            self.MODEL_ID, torch_dtype=dtype
        )
        self._model.eval()
        self._model.to(self.device)

        print("[captioner] ViT-GPT2 ready")

    @property
    def model(self):
        if self._model is None:
            self._load()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self._load()
        return self._processor

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._load()
        return self._tokenizer

    def caption(self, frame: np.ndarray) -> tuple[str, float]:
        import torch

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)

        t0 = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(
                pixel_values,
                max_length=self.max_length,
                num_beams=self.num_beams,
            )
        elapsed = time.time() - t0

        caption = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return caption, elapsed


class RemoteCaptioner:
    """Sends frames to the laptop inference server instead of running locally."""

    def __init__(self, server_url: str, prompt: str | None = None, timeout: float = 10.0):
        self.server_url = server_url.rstrip("/")
        self.prompt = prompt
        self.timeout = timeout

    def caption(self, frame: np.ndarray) -> tuple[str, float]:
        import urllib.request
        import urllib.parse
        import json

        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError("failed to encode frame")

        url = f"{self.server_url}/caption"
        if self.prompt:
            url += "?" + urllib.parse.urlencode({"prompt": self.prompt})

        req = urllib.request.Request(
            url,
            data=buf.tobytes(),
            headers={"Content-Type": "application/octet-stream"},
            method="POST",
        )

        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read())
        elapsed = time.time() - t0

        return body["caption"], elapsed


class VideoCaptioner:
    """
    Combines camera capture + frame sampling + captioning.
    Uses RemoteCaptioner when server_url is set, ImageCaptioner otherwise.
    Keeps the latest caption available for the web UI.
    """

    def __init__(self, camera_id=0, resolution=(640, 480),
                 sample_interval=2.0, server_url: str | None = None,
                 prompt: str | None = None, **captioner_kwargs):
        self.camera_id = camera_id
        self.resolution = resolution
        self.sample_interval = sample_interval
        if server_url:
            self.captioner = RemoteCaptioner(server_url, prompt=prompt)
        else:
            self.captioner = ImageCaptioner(**captioner_kwargs)
        self.last_caption = "warming up …"
        self.last_inference_ms = 0.0
        self.fps = 0.0
        self._cap = None

    def open_camera(self):
        self._cap = cv2.VideoCapture(self.camera_id)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open camera {self.camera_id}")

    def release(self):
        if self._cap:
            self._cap.release()

    def read_frame(self) -> np.ndarray | None:
        if self._cap is None:
            self.open_camera()
        ret, frame = self._cap.read()
        return frame if ret else None

    def update_caption(self, frame: np.ndarray):
        text, elapsed = self.captioner.caption(frame)
        self.last_caption = text
        self.last_inference_ms = elapsed * 1000
        print(f"[captioner] caption updated: {text} ({self.last_inference_ms:.0f}ms)")
        return text

    def draw_overlay(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1

        # Wrap caption to fit frame width
        words = self.last_caption.split()
        lines, line = [], ""
        for word in words:
            test = (line + " " + word).strip()
            (tw, _), _ = cv2.getTextSize(test, font, font_scale, thickness)
            if tw > w - 20 and line:
                lines.append(line)
                line = word
            else:
                line = test
        if line:
            lines.append(line)

        line_h = 20
        bar_h = line_h * len(lines) + 24
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        for i, ln in enumerate(lines):
            y = h - bar_h + 16 + i * line_h
            cv2.putText(frame, ln, (10, y), font, font_scale,
                        (255, 255, 255), thickness, cv2.LINE_AA)

        stats = f"Inference: {self.last_inference_ms:.0f}ms | FPS: {self.fps:.1f}"
        cv2.putText(frame, stats, (10, h - 5), font,
                    0.4, (180, 180, 180), 1, cv2.LINE_AA)

        return frame
