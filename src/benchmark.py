"""
Benchmarking & exploration tool for the video captioning system.
Grade [B]: explore frame rate, sample rate, resolution, and multi-object
impact on accuracy and speed.

Usage:
    python benchmark.py                  # run all benchmarks
    python benchmark.py --resolution     # resolution sweep only
    python benchmark.py --beams          # beam search sweep only
    python benchmark.py --sample-rate    # sample rate sweep only
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from difflib import SequenceMatcher

import cv2
import numpy as np

from captioner import ImageCaptioner

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def capture_test_frame(camera_id=0, width=640, height=480):
    cap = cv2.VideoCapture(camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Failed to capture frame")
    return frame


def resize_frame(frame, width, height):
    return cv2.resize(frame, (width, height))


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def _tokenize(text: str) -> list[str]:
    norm = _normalize_text(text)
    return norm.split() if norm else []


def _token_f1(pred: str, ref: str) -> tuple[float, float, float]:
    pred_toks = _tokenize(pred)
    ref_toks = _tokenize(ref)
    if not pred_toks and not ref_toks:
        return 1.0, 1.0, 1.0
    if not pred_toks or not ref_toks:
        return 0.0, 0.0, 0.0

    pred_counts = {}
    ref_counts = {}
    for tok in pred_toks:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1
    for tok in ref_toks:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    overlap = 0
    for tok, cnt in pred_counts.items():
        if tok in ref_counts:
            overlap += min(cnt, ref_counts[tok])

    precision = overlap / len(pred_toks)
    recall = overlap / len(ref_toks)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def _jaccard(pred: str, ref: str) -> float:
    p = set(_tokenize(pred))
    r = set(_tokenize(ref))
    if not p and not r:
        return 1.0
    denom = len(p | r)
    return len(p & r) / denom if denom else 0.0


def _string_similarity(pred: str, ref: str) -> float:
    return SequenceMatcher(None, _normalize_text(pred), _normalize_text(ref)).ratio()


def _score_prediction(pred: str, refs: list[str]) -> dict:
    best = None
    for ref in refs:
        prec, rec, f1 = _token_f1(pred, ref)
        exact = 1.0 if _normalize_text(pred) == _normalize_text(ref) else 0.0
        jacc = _jaccard(pred, ref)
        sim = _string_similarity(pred, ref)
        row = {
            "reference": ref,
            "exact_match": exact,
            "token_precision": prec,
            "token_recall": rec,
            "token_f1": f1,
            "jaccard": jacc,
            "string_similarity": sim,
        }
        if best is None or row["token_f1"] > best["token_f1"]:
            best = row
    return best if best is not None else {
        "reference": "",
        "exact_match": 0.0,
        "token_precision": 0.0,
        "token_recall": 0.0,
        "token_f1": 0.0,
        "jaccard": 0.0,
        "string_similarity": 0.0,
    }


def _parse_ref_list(raw: str) -> list[str]:
    if not raw:
        return []
    if "|" in raw:
        refs = [x.strip() for x in raw.split("|")]
    elif ";" in raw:
        refs = [x.strip() for x in raw.split(";")]
    else:
        refs = [raw.strip()]
    return [r for r in refs if r]


def load_accuracy_dataset(path: str) -> list[dict]:
    """
    Load labeled image-caption samples.

    Supported formats:
      - CSV with columns: image, reference OR references
      - JSON list with objects: {"image": "...", "reference": "..."}
      - JSON list with objects: {"image": "...", "captions": ["...", ...]}
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    items = []
    base = os.path.dirname(path)

    if path.lower().endswith(".csv"):
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_rel = (row.get("image") or row.get("image_path") or "").strip()
                refs_raw = row.get("references") or row.get("reference") or ""
                refs = _parse_ref_list(refs_raw)
                if not image_rel or not refs:
                    continue
                image_path = image_rel if os.path.isabs(image_rel) else os.path.join(base, image_rel)
                items.append({"image_path": image_path, "references": refs})
    elif path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("JSON dataset must be a list of objects")
        for row in data:
            image_rel = (row.get("image") or row.get("image_path") or "").strip()
            refs = row.get("captions") or row.get("references")
            if refs is None:
                ref_single = row.get("reference", "")
                refs = [ref_single] if ref_single else []
            if not isinstance(refs, list):
                refs = _parse_ref_list(str(refs))
            refs = [str(r).strip() for r in refs if str(r).strip()]
            if not image_rel or not refs:
                continue
            image_path = image_rel if os.path.isabs(image_rel) else os.path.join(base, image_rel)
            items.append({"image_path": image_path, "references": refs})
    else:
        raise ValueError("Unsupported dataset format. Use .csv or .json")

    if not items:
        raise ValueError("No valid samples found in dataset")
    return items


def benchmark_accuracy(captioner: ImageCaptioner, dataset_path: str, max_samples: int = 0):
    """Evaluate caption quality on a labeled image dataset."""
    samples = load_accuracy_dataset(dataset_path)
    if max_samples > 0:
        samples = samples[:max_samples]

    rows = []
    print(f"  loaded {len(samples)} labeled samples")

    for i, sample in enumerate(samples, start=1):
        image = cv2.imread(sample["image_path"])
        if image is None:
            print(f"  [{i}/{len(samples)}] skip unreadable image: {sample['image_path']}")
            continue

        pred, elapsed = captioner.caption(image)
        score = _score_prediction(pred, sample["references"])
        row = {
            "index": i,
            "image_path": sample["image_path"],
            "prediction": pred,
            "best_reference": score["reference"],
            "inference_ms": round(elapsed * 1000, 1),
            "exact_match": round(score["exact_match"], 4),
            "token_precision": round(score["token_precision"], 4),
            "token_recall": round(score["token_recall"], 4),
            "token_f1": round(score["token_f1"], 4),
            "jaccard": round(score["jaccard"], 4),
            "string_similarity": round(score["string_similarity"], 4),
        }
        rows.append(row)
        print(
            f"  [{i}/{len(samples)}] f1={row['token_f1']:.3f} "
            f"sim={row['string_similarity']:.3f} "
            f"({row['inference_ms']:.0f}ms)"
        )

    if not rows:
        print("  [accuracy] no rows produced (all images unreadable?)")
        return []

    summary = {
        "index": "AVG",
        "image_path": "-",
        "prediction": "-",
        "best_reference": "-",
        "inference_ms": round(float(np.mean([r["inference_ms"] for r in rows])), 1),
        "exact_match": round(float(np.mean([r["exact_match"] for r in rows])), 4),
        "token_precision": round(float(np.mean([r["token_precision"] for r in rows])), 4),
        "token_recall": round(float(np.mean([r["token_recall"] for r in rows])), 4),
        "token_f1": round(float(np.mean([r["token_f1"] for r in rows])), 4),
        "jaccard": round(float(np.mean([r["jaccard"] for r in rows])), 4),
        "string_similarity": round(float(np.mean([r["string_similarity"] for r in rows])), 4),
    }
    rows.append(summary)

    print("  ─ summary ─")
    print(f"  exact match:      {summary['exact_match']:.4f}")
    print(f"  token precision:  {summary['token_precision']:.4f}")
    print(f"  token recall:     {summary['token_recall']:.4f}")
    print(f"  token F1:         {summary['token_f1']:.4f}")
    print(f"  jaccard:          {summary['jaccard']:.4f}")
    print(f"  string similarity:{summary['string_similarity']:.4f}")

    out_path = os.path.join(LOG_DIR, "bench_accuracy.csv")
    _write_csv(
        out_path,
        rows,
        [
            "index",
            "image_path",
            "prediction",
            "best_reference",
            "inference_ms",
            "exact_match",
            "token_precision",
            "token_recall",
            "token_f1",
            "jaccard",
            "string_similarity",
        ],
    )
    return rows


# ── Resolution sweep ──────────────────────────────────────────────
def benchmark_resolution(captioner: ImageCaptioner, frame_full: np.ndarray):
    """Measure inference time at various resolutions."""
    resolutions = [
        (160, 120), (320, 240), (480, 360),
        (640, 480), (800, 600), (1280, 720),
    ]
    results = []
    for w, h in resolutions:
        resized = resize_frame(frame_full, w, h)
        # warm-up
        captioner.caption(resized)
        # timed run (average 3)
        times = []
        captions = []
        for _ in range(3):
            text, elapsed = captioner.caption(resized)
            times.append(elapsed)
            captions.append(text)
        avg_ms = np.mean(times) * 1000
        results.append({
            "resolution": f"{w}x{h}",
            "avg_ms": round(avg_ms, 1),
            "caption": captions[-1],
        })
        print(f"  {w}x{h}: {avg_ms:.1f} ms – \"{captions[-1]}\"")

    path = os.path.join(LOG_DIR, "bench_resolution.csv")
    _write_csv(path, results, ["resolution", "avg_ms", "caption"])
    return results


# ── Beam-search sweep ─────────────────────────────────────────────
def benchmark_beams(frame: np.ndarray):
    """Measure how beam count affects speed and caption quality."""
    beam_counts = [1, 2, 3, 5, 8]
    results = []
    for b in beam_counts:
        cap = ImageCaptioner(num_beams=b, max_length=30, use_fp16=True)
        # warm-up
        cap.caption(frame)
        times = []
        captions = []
        for _ in range(3):
            text, elapsed = cap.caption(frame)
            times.append(elapsed)
            captions.append(text)
        avg_ms = np.mean(times) * 1000
        results.append({
            "beams": b,
            "avg_ms": round(avg_ms, 1),
            "caption": captions[-1],
        })
        print(f"  beams={b}: {avg_ms:.1f} ms – \"{captions[-1]}\"")

    path = os.path.join(LOG_DIR, "bench_beams.csv")
    _write_csv(path, results, ["beams", "avg_ms", "caption"])
    return results


# ── Max-length sweep ──────────────────────────────────────────────
def benchmark_max_length(captioner: ImageCaptioner, frame: np.ndarray):
    """Measure how max caption length affects speed."""
    lengths = [10, 20, 30, 50, 80]
    results = []
    orig_len = captioner.max_length
    for ml in lengths:
        captioner.max_length = ml
        captioner.caption(frame)  # warm-up
        times = []
        captions = []
        for _ in range(3):
            text, elapsed = captioner.caption(frame)
            times.append(elapsed)
            captions.append(text)
        avg_ms = np.mean(times) * 1000
        results.append({
            "max_length": ml,
            "avg_ms": round(avg_ms, 1),
            "caption": captions[-1],
        })
        print(f"  max_length={ml}: {avg_ms:.1f} ms – \"{captions[-1]}\"")
    captioner.max_length = orig_len

    path = os.path.join(LOG_DIR, "bench_max_length.csv")
    _write_csv(path, results, ["max_length", "avg_ms", "caption"])
    return results


# ── FP16 vs FP32 ─────────────────────────────────────────────────
def benchmark_precision(frame: np.ndarray):
    """Compare FP32 vs FP16 inference."""
    results = []
    for fp16 in [False, True]:
        label = "fp16" if fp16 else "fp32"
        cap = ImageCaptioner(use_fp16=fp16, num_beams=3, max_length=30)
        cap.caption(frame)  # warm-up
        times = []
        for _ in range(3):
            _, elapsed = cap.caption(frame)
            times.append(elapsed)
        avg_ms = np.mean(times) * 1000
        results.append({"precision": label, "avg_ms": round(avg_ms, 1)})
        print(f"  {label}: {avg_ms:.1f} ms")

    path = os.path.join(LOG_DIR, "bench_precision.csv")
    _write_csv(path, results, ["precision", "avg_ms"])
    return results


# ── Sample-rate simulation ────────────────────────────────────────
def benchmark_sample_rate(captioner: ImageCaptioner, camera_id=0):
    """
    Simulate different sample intervals and report effective throughput.
    Captures from live camera for 10 seconds at each interval.
    """
    intervals = [0.5, 1.0, 2.0, 5.0]
    results = []

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("  [skip] camera not available for sample-rate benchmark")
        return results

    for interval in intervals:
        captions_generated = 0
        t_start = time.time()
        last_sample = 0
        duration = min(10, interval * 5)  # run for a reasonable time

        while time.time() - t_start < duration:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.time()
            if now - last_sample >= interval:
                captioner.caption(frame)
                captions_generated += 1
                last_sample = now

        elapsed = time.time() - t_start
        cps = captions_generated / max(elapsed, 0.001)
        results.append({
            "interval_s": interval,
            "captions": captions_generated,
            "elapsed_s": round(elapsed, 1),
            "captions_per_sec": round(cps, 3),
        })
        print(f"  interval={interval}s: {captions_generated} captions in "
              f"{elapsed:.1f}s ({cps:.3f} cap/s)")

    cap.release()

    path = os.path.join(LOG_DIR, "bench_sample_rate.csv")
    _write_csv(path, results, ["interval_s", "captions", "elapsed_s", "captions_per_sec"])
    return results


# ── helpers ────────────────────────────────────────────────────────
def _write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  → saved {path}")


# ── CLI ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Video captioning benchmarks")
    parser.add_argument("--resolution", action="store_true")
    parser.add_argument("--beams", action="store_true")
    parser.add_argument("--max-length", action="store_true")
    parser.add_argument("--precision", action="store_true")
    parser.add_argument("--sample-rate", action="store_true")
    parser.add_argument("--accuracy", action="store_true",
                        help="Run caption accuracy benchmark on labeled image dataset")
    parser.add_argument("--accuracy-dataset", type=str,
                        default=os.path.join(os.path.dirname(__file__), "..", "samples", "accuracy.csv"),
                        help="Path to CSV/JSON labeled dataset for --accuracy")
    parser.add_argument("--accuracy-max-samples", type=int, default=0,
                        help="Limit number of accuracy samples (0 = all)")
    parser.add_argument("--all", action="store_true", default=True)
    args = parser.parse_args()

    run_all = not any([args.resolution, args.beams, args.max_length,
                       args.precision, args.sample_rate, args.accuracy])

    print("[benchmark] capturing test frame …")
    frame = capture_test_frame()
    print(f"  frame shape: {frame.shape}")

    captioner = ImageCaptioner(use_fp16=True, num_beams=3, max_length=30)
    # Force model load
    print("[benchmark] loading model …")
    captioner.caption(frame)

    if run_all or args.resolution:
        print("\n═══ Resolution sweep ═══")
        benchmark_resolution(captioner, frame)

    if run_all or args.beams:
        print("\n═══ Beam-search sweep ═══")
        benchmark_beams(frame)

    if run_all or args.max_length:
        print("\n═══ Max-length sweep ═══")
        benchmark_max_length(captioner, frame)

    if run_all or args.precision:
        print("\n═══ Precision (FP32 vs FP16) ═══")
        benchmark_precision(frame)

    if run_all or args.sample_rate:
        print("\n═══ Sample-rate sweep ═══")
        benchmark_sample_rate(captioner)

    if run_all or args.accuracy:
        print("\n═══ Accuracy benchmark ═══")
        if os.path.exists(args.accuracy_dataset):
            benchmark_accuracy(
                captioner,
                dataset_path=args.accuracy_dataset,
                max_samples=args.accuracy_max_samples,
            )
        else:
            print("  [skip] dataset not found:")
            print(f"        {args.accuracy_dataset}")
            print("  create a CSV/JSON dataset and rerun with --accuracy")

    print("\n[benchmark] done – results in logs/")


if __name__ == "__main__":
    main()
