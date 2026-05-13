"""
Image captioning module for Jetson Nano.
Uses ViT-GPT2 (nlpconnect/vit-gpt2-image-captioning) to generate real captions.
"""

import time
import cv2
import numpy as np
from PIL import Image


class ImageCaptioner:
    """Image captioner using ViT-GPT2 — generates real captions from frames."""

    MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"

    def __init__(self, device="cpu", use_fp16=False, max_length=30, num_beams=3):
        self.device = device
        self.use_fp16 = use_fp16
        self.max_length = max_length
        self.num_beams = num_beams
        self._model = None
        self._processor = None
        self._tokenizer = None

    # ── lazy loading ───────────────────────────────────────────────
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

    # ── public API ─────────────────────────────────────────────────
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


class VideoCaptioner:
    """
    Combines camera capture + frame sampling + image captioning.
    Keeps the latest caption available for the web UI.
    """

    def __init__(self, camera_id=0, resolution=(640, 480),
                 sample_interval=2.0, **captioner_kwargs):
        self.camera_id = camera_id
        self.resolution = resolution
        self.sample_interval = sample_interval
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
        """Draw the latest caption + stats on the frame."""
        h, w = frame.shape[:2]
        overlay = frame.copy()

        # Semi-transparent black bar at the bottom
        bar_h = 60
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

        # Caption text
        cv2.putText(frame, self.last_caption,
                    (10, h - 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)

        # Stats line
        stats = f"Inference: {self.last_inference_ms:.0f}ms | FPS: {self.fps:.1f}"
        cv2.putText(frame, stats,
                    (10, h - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (200, 200, 200), 1, cv2.LINE_AA)

        return frame
