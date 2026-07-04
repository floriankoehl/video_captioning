"""
Nano Caption – lightweight video captioning on Jetson Nano.

Modes of operation:
  python main.py              → launch Flask web server (default)
  python main.py --headless   → terminal-only captioning (no web UI)

For benchmarking and model optimization, run benchmark.py / optimizer.py
directly — they are standalone scripts, not modes of this CLI.
"""

import argparse
import sys


def run_headless(args):
    """Terminal-only captioning loop — no web server."""
    import cv2
    from sampler import FrameSampler
    from captioner import ImageCaptioner

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("Camera not accessible")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    print(f"Camera opened ({args.width}x{args.height})")

    captioner = ImageCaptioner(
        use_fp16=not args.fp32,
        max_length=args.max_length,
        num_beams=args.beams,
    )
    sampler = FrameSampler(interval=args.interval)

    print("Starting headless caption pipeline …")
    print("(Press Ctrl+C to stop)\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if sampler.should_sample():
                text, elapsed = captioner.caption(frame)
                print(f"[{elapsed*1000:.0f}ms] {text}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cap.release()


def run_web(args):
    """Launch the Flask web UI."""
    # Patch config before importing app
    from app import main as app_main, config
    config["camera_id"] = args.camera
    config["resolution"] = [args.width, args.height]
    config["sample_interval"] = args.interval
    config["use_fp16"] = not args.fp32
    config["max_length"] = args.max_length
    config["num_beams"] = args.beams
    config["server_url"] = args.server_url or ""
    config["prompt"] = args.prompt or ""
    app_main()


def main():
    parser = argparse.ArgumentParser(description="Nano Caption – Jetson video captioning")
    parser.add_argument("--headless", action="store_true",
                        help="Run in terminal mode (no web UI)")
    parser.add_argument("--camera", type=int, default=0,
                        help="Camera device index (default: 0)")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Seconds between captions (default: 2)")
    parser.add_argument("--beams", type=int, default=3,
                        help="Beam search width (default: 3)")
    parser.add_argument("--max-length", type=int, default=30,
                        help="Max caption token length (default: 30)")
    parser.add_argument("--fp32", action="store_true",
                        help="Use FP32 instead of FP16")
    parser.add_argument("--server-url", type=str, default="",
                        help="Offload captioning to this laptop inference server "
                             "(e.g. http://<laptop-ip>:5001) instead of running ViT-GPT2 locally")
    parser.add_argument("--prompt", type=str, default="",
                        help="Optional prompt passed to the remote server (e.g. for BLIP-2)")
    args = parser.parse_args()

    if args.headless:
        run_headless(args)
    else:
        run_web(args)


if __name__ == "__main__":
    main()