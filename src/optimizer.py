"""
Model optimization tools for the video captioning system.
Grade [A]: quantization, pruning, and lightweight architecture exploration.

Usage:
    python optimizer.py --quantize         # export INT8-quantized model
    python optimizer.py --export-onnx      # export ONNX model
    python optimizer.py --compare          # compare all variants
"""

import argparse
import os
import time

import cv2
import numpy as np

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "logs")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def capture_test_frame(camera_id=0):
    cap = cv2.VideoCapture(camera_id)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Cannot capture frame")
    return frame


# ── Dynamic quantization (INT8 weights) ───────────────────────────
def quantize_dynamic():
    """
    Apply PyTorch dynamic quantization to the decoder (GPT-2) layers.
    This quantizes Linear layers to INT8, reducing model size and
    speeding up CPU inference.
    """
    import torch
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

    model_id = "nlpconnect/vit-gpt2-image-captioning"
    print(f"[optimizer] loading {model_id} …")
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.eval()

    print("[optimizer] applying dynamic quantization (INT8) to decoder …")
    quantized_model = torch.quantization.quantize_dynamic(
        model, {torch.nn.Linear}, dtype=torch.qint8
    )

    save_path = os.path.join(MODELS_DIR, "vit-gpt2-quantized")
    quantized_model.save_pretrained(save_path)

    # Also save processor/tokenizer alongside
    ViTImageProcessor.from_pretrained(model_id).save_pretrained(save_path)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(save_path)

    # Report size reduction
    orig_size = _dir_size(
        os.path.join(torch.hub.get_dir(), "hub")  # rough proxy
    ) if False else "N/A"

    print(f"[optimizer] quantized model saved to {save_path}")
    print(f"[optimizer] model dir size: {_dir_size(save_path) / 1e6:.1f} MB")
    return save_path


# ── ONNX export ───────────────────────────────────────────────────
def export_onnx():
    """
    Export the ViT encoder to ONNX for potential TensorRT acceleration.
    (The decoder is auto-regressive so harder to export fully.)
    """
    import torch
    from transformers import ViTModel, ViTImageProcessor
    from PIL import Image

    model_id = "nlpconnect/vit-gpt2-image-captioning"
    print(f"[optimizer] loading ViT encoder from {model_id} …")

    from transformers import VisionEncoderDecoderModel
    full_model = VisionEncoderDecoderModel.from_pretrained(model_id)
    encoder = full_model.encoder
    encoder.eval()

    processor = ViTImageProcessor.from_pretrained(model_id)

    # Create dummy input
    dummy_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    inputs = processor(images=dummy_image, return_tensors="pt")

    onnx_path = os.path.join(MODELS_DIR, "vit_encoder.onnx")
    print(f"[optimizer] exporting encoder to {onnx_path} …")

    torch.onnx.export(
        encoder,
        (inputs.pixel_values,),
        onnx_path,
        input_names=["pixel_values"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "pixel_values": {0: "batch"},
            "last_hidden_state": {0: "batch"},
        },
        opset_version=14,
    )
    print(f"[optimizer] ONNX encoder saved ({os.path.getsize(onnx_path) / 1e6:.1f} MB)")
    return onnx_path


# ── Pruning (structured) ─────────────────────────────────────────
def prune_model(amount=0.3):
    """
    Apply unstructured L1 pruning to Linear layers in the decoder.
    `amount` = fraction of weights to zero out (0.3 = 30%).
    """
    import torch
    import torch.nn.utils.prune as prune
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

    model_id = "nlpconnect/vit-gpt2-image-captioning"
    print(f"[optimizer] loading {model_id} …")
    model = VisionEncoderDecoderModel.from_pretrained(model_id)
    model.eval()

    # Prune all Linear layers in the decoder
    pruned_count = 0
    for name, module in model.decoder.named_modules():
        if isinstance(module, torch.nn.Linear):
            prune.l1_unstructured(module, name="weight", amount=amount)
            prune.remove(module, "weight")  # make pruning permanent
            pruned_count += 1

    print(f"[optimizer] pruned {pruned_count} Linear layers at {amount*100:.0f}% sparsity")

    save_path = os.path.join(MODELS_DIR, f"vit-gpt2-pruned-{int(amount*100)}")
    model.save_pretrained(save_path)
    ViTImageProcessor.from_pretrained(model_id).save_pretrained(save_path)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(save_path)

    print(f"[optimizer] pruned model saved to {save_path}")
    return save_path


# ── Compare all variants ─────────────────────────────────────────
def compare_variants(frame: np.ndarray):
    """Benchmark original vs quantized vs pruned models."""
    import torch
    from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
    from PIL import Image

    model_id = "nlpconnect/vit-gpt2-image-captioning"
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)

    variants = [
        ("original (fp32)", model_id, False),
        ("original (fp16)", model_id, True),
    ]
    # Check for quantized/pruned models
    quant_path = os.path.join(MODELS_DIR, "vit-gpt2-quantized")
    if os.path.isdir(quant_path):
        variants.append(("quantized (int8)", quant_path, False))
    pruned_path = os.path.join(MODELS_DIR, "vit-gpt2-pruned-30")
    if os.path.isdir(pruned_path):
        variants.append(("pruned 30%", pruned_path, False))

    print(f"\n{'Variant':<25} {'Avg ms':>8} {'Caption'}")
    print("─" * 80)

    for label, path, fp16 in variants:
        try:
            dtype = torch.float16 if fp16 else torch.float32
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if fp16 and device != "cuda":
                continue  # fp16 only benefits on GPU

            processor = ViTImageProcessor.from_pretrained(path)
            tokenizer = AutoTokenizer.from_pretrained(path)
            model = VisionEncoderDecoderModel.from_pretrained(
                path, torch_dtype=dtype
            ).to(device)
            model.eval()

            pixel_values = processor(images=image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(device, dtype=dtype)

            # Warm-up
            with torch.no_grad():
                model.generate(pixel_values, max_length=30, num_beams=3)

            # Timed runs
            times = []
            text = ""
            for _ in range(3):
                t0 = time.time()
                with torch.no_grad():
                    ids = model.generate(pixel_values, max_length=30, num_beams=3)
                times.append(time.time() - t0)
                text = tokenizer.decode(ids[0], skip_special_tokens=True).strip()

            avg_ms = np.mean(times) * 1000
            print(f"{label:<25} {avg_ms:>7.1f}  {text}")
        except Exception as e:
            print(f"{label:<25} {'ERROR':>8}  {e}")

    print()


# ── helpers ────────────────────────────────────────────────────────
def _dir_size(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total


# ── CLI ────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Model optimization tools")
    parser.add_argument("--quantize", action="store_true",
                        help="Apply dynamic INT8 quantization")
    parser.add_argument("--export-onnx", action="store_true",
                        help="Export ViT encoder to ONNX")
    parser.add_argument("--prune", type=float, default=None, metavar="AMOUNT",
                        help="Prune decoder Linear layers (e.g. 0.3 = 30%%)")
    parser.add_argument("--compare", action="store_true",
                        help="Benchmark all available model variants")

    args = parser.parse_args()

    if not any([args.quantize, args.export_onnx, args.prune is not None, args.compare]):
        parser.print_help()
        return

    if args.quantize:
        print("\n═══ Dynamic Quantization (INT8) ═══")
        quantize_dynamic()

    if args.export_onnx:
        print("\n═══ ONNX Export ═══")
        export_onnx()

    if args.prune is not None:
        print(f"\n═══ Pruning ({args.prune*100:.0f}%) ═══")
        prune_model(amount=args.prune)

    if args.compare:
        print("\n═══ Comparing Model Variants ═══")
        frame = capture_test_frame()
        compare_variants(frame)


if __name__ == "__main__":
    main()
