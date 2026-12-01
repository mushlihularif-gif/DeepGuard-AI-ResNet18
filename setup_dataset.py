"""One-command setup to populate D:\\DeepGuard-AI-ResNet18\\dataset\\ with 1,314 public modern images.

Combines:
1. fetch_modern_dataset.py (MagicBrush partial edits + OpenFake supplement_edit + OpenFake core)
2. fetch_gemini_watermark_dataset.py (bitmind/nano-banana + Gemini bottom-right sparkle samples)
3. fetch_multi_generator_dataset.py (GPT-Image, DALL-E 3, Grok-2, Qwen-Image, Meta AI Emu, Imagen 3/4, Midjourney 6, Ideogram 3, Seedream 4)

All splits stay 50:50 balanced (REAL vs FAKE), deduplicated by 64x64 RGB hash, and free of private photos.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(script_name, extra_args=None):
    cmd = [sys.executable, str(ROOT / script_name)] + (extra_args or [])
    print("\n" + "=" * 74)
    print(" MENJALANKAN:", " ".join(cmd))
    print("=" * 74, flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main():
    run_step("fetch_modern_dataset.py", ["--preset", "quick"])
    run_step("fetch_gemini_watermark_dataset.py", ["--train-gemini", "150", "--val-gemini", "35"])
    run_step("fetch_multi_generator_dataset.py")
    print("\n" + "=" * 74)
    print("[SELESAI] Seluruh 1.314 citra dataset publik siap digunakan di Portal Admin!")
    print("Jika memiliki arsip foto lokal (mis. dataset_lokal_kelompok8.zip),")
    print("unggah lewat Portal Admin -> Tab 2 (Dataset) -> Impor Dataset Massal (.ZIP).")
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
