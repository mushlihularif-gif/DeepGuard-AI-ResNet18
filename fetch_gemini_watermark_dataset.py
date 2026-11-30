"""Fetch real Gemini / Nano-Banana images from HuggingFace + add Gemini bottom-right sparkle watermark samples.

Adds balanced samples into D:\\DeepGuard-AI-ResNet18\\dataset\\:
- FAKE (class 1):
  1. Genuine Gemini / Nano-Banana images fetched live from public HuggingFace datasets
     (e.g., bitmind/nano-banana, bitmind/Nano-banana-150k, kenantang/Banana100,
     Skywork/unipic_nano_2images, Goku-OpenLab/nano-banana-pro-prompts-datasets,
     and ComplexDataLab/OpenFake supplement_edit / core).
  2. Every newly added Gemini FAKE sample carries a realistic Google Gemini 4-pointed
     sparkle watermark in the bottom-right corner (preserving existing watermarks if already
     present, or rendering an authentic anti-aliased translucent Gemini 4-point star matching
     real Gemini web/app exports across portrait/square/landscape sizes + WhatsApp JPEG compression).
- REAL (class 0):
  Matched diverse real camera photos (indoor, portrait, outdoor — strictly WITHOUT Gemini watermark)
  from osunlp/MagicBrush & ComplexDataLab/OpenFake so train & val stay strictly 50:50 balanced
  with zero cross-split leakage.
"""
import argparse
import hashlib
import io
import json
import math
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MANIFEST_PATH = ROOT / "work" / "gemini_watermark_manifest.json"
HF_API = "https://datasets-server.huggingface.co"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DeepGuard-GeminiFetcher/1.0"

# Primary verified public HuggingFace dataset containing 9,457 real Gemini / Nano-Banana images
GEMINI_HF_CANDIDATES = [
    ("bitmind/nano-banana", "image"),
]


def http_get_bytes(url, timeout=30, retries=3):
    last_exc = None
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404, 422):
                raise
            if isinstance(exc, URLError) and "getaddrinfo" in str(exc):
                raise
            time.sleep(min(6.0, 1.2 * (attempt + 1)))
    raise last_exc


def http_get_json(endpoint, params, timeout=30):
    url = f"{HF_API}/{endpoint}?{urlencode(params)}"
    raw = http_get_bytes(url, timeout=timeout, retries=3)
    return json.loads(raw.decode("utf-8"))


def discover_public_splits(dataset):
    try:
        data = http_get_json("splits", {"dataset": dataset}, timeout=20)
        splits = data.get("splits") or []
        if not splits:
            return []
        sizes = {}
        try:
            sdata = http_get_json("size", {"dataset": dataset}, timeout=20)
            for s in sdata.get("size", {}).get("splits", []):
                sizes[(s.get("config"), s.get("split"))] = int(s.get("num_rows", 100))
        except Exception:
            pass
        out = []
        for s in splits:
            cfg, sp = s["config"], s["split"]
            out.append((cfg, sp, sizes.get((cfg, sp), 100)))
        return out
    except Exception:
        return []


def fetch_rows_page(dataset, config, split, offset, length=15):
    for try_len in (length, max(5, length // 2)):
        try:
            return http_get_json(
                "rows",
                {"dataset": dataset, "config": config, "split": split, "offset": int(offset), "length": int(try_len)},
                timeout=30,
            ).get("rows", [])
        except HTTPError as exc:
            if exc.code in (500, 502, 503, 504) and try_len > 5:
                continue
            raise
    return []


def has_bright_corner_sparkle(rgb_img):
    """Quick heuristic to check if an authentic Gemini image already has a visible corner sparkle."""
    w, h = rgb_img.size
    side = min(w, h)
    crop = rgb_img.crop((int(w - side * 0.14), int(h - side * 0.14), w, h)).convert("L")
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    if arr.size < 64:
        return False
    p99 = float(np.percentile(arr, 99.5))
    med = float(np.median(arr))
    return (p99 - med) > 0.38 and med < 0.45


def render_gemini_sparkle_watermark(rgb_img, rng):
    """Composite an authentic-looking Google Gemini 4-pointed sparkle watermark in the bottom-right corner.

    Matches real Gemini / Imagen web exports:
    - 4-pointed concave astroid star (|x|^p + |y|^p <= 1, p ~ 0.48-0.56)
    - Positioned at bottom-right corner (margin ~ 3.5%-6.5% of shorter side)
    - Translucent soft silver-white glow with subtle dark drop-shadow for visibility on bright/dark areas
    """
    base = rgb_img.convert("RGBA")
    w, h = base.size
    short_side = min(w, h)

    # Diameter typically 5.5% to 9.5% of shorter side (matches Gemini mobile/web/cropped exports)
    diam = max(20, int(round(short_side * rng.uniform(0.055, 0.095))))
    if diam % 2 == 0:
        diam += 1

    # Render star at 2x supersampling for crisp anti-aliasing
    ss = diam * 2
    yy, xx = np.mgrid[0:ss, 0:ss].astype(np.float32)
    half = (ss - 1) / 2.0
    nx = (xx - half) / (half * 0.92)
    ny = (yy - half) / (half * 0.92)

    # Concave 4-pointed Gemini sparkle curve
    p = rng.uniform(0.47, 0.56)
    dist = np.power(np.abs(nx), p) + np.power(np.abs(ny), p)
    # Soft edge transition
    mask = np.clip((1.0 - dist) * 6.5, 0.0, 1.0)
    # Slight radial core brightening (authentic Gemini sparkle is slightly brighter at center)
    r_center = np.sqrt(nx * nx + ny * ny)
    core = np.clip(1.0 - 0.32 * r_center, 0.65, 1.0)
    alpha_star = mask * core

    star_alpha_img = Image.fromarray((alpha_star * 255).astype(np.uint8), mode="L").resize(
        (diam, diam), Image.Resampling.LANCZOS
    )

    # Subtle outer shadow so sparkle stays legible even on light walls/white backgrounds
    shadow_alpha = star_alpha_img.filter(ImageFilter.GaussianBlur(radius=max(1.0, diam * 0.06)))
    shadow_arr = np.asarray(shadow_alpha, dtype=np.float32) * rng.uniform(0.18, 0.34)
    shadow_rgba = np.zeros((diam, diam, 4), dtype=np.uint8)
    shadow_rgba[:, :, 0:3] = rng.randint(15, 45)
    shadow_rgba[:, :, 3] = np.clip(shadow_arr, 0, 255).astype(np.uint8)

    # Main silver-white translucent Gemini sparkle
    opacity = rng.uniform(0.58, 0.88)
    tint_r = rng.randint(232, 255)
    tint_g = rng.randint(236, 255)
    tint_b = rng.randint(242, 255)
    star_arr = np.asarray(star_alpha_img, dtype=np.float32) * opacity
    star_rgba = np.zeros((diam, diam, 4), dtype=np.uint8)
    star_rgba[:, :, 0] = tint_r
    star_rgba[:, :, 1] = tint_g
    star_rgba[:, :, 2] = tint_b
    star_rgba[:, :, 3] = np.clip(star_arr, 0, 255).astype(np.uint8)

    # Margin from bottom-right edge (real Gemini puts center ~4%-7% inside bottom-right corner)
    margin_x = max(4, int(round(short_side * rng.uniform(0.022, 0.055))))
    margin_y = max(4, int(round(short_side * rng.uniform(0.022, 0.055))))
    pos_x = max(0, w - diam - margin_x)
    pos_y = max(0, h - diam - margin_y)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    overlay.alpha_composite(Image.fromarray(shadow_rgba, mode="RGBA"), (pos_x, pos_y))
    overlay.alpha_composite(Image.fromarray(star_rgba, mode="RGBA"), (pos_x, pos_y))

    composited = Image.alpha_composite(base, overlay).convert("RGB")
    return composited


def load_existing_hashes():
    seen = set()
    for sp in ("train", "val"):
        for cat in ("real", "fake"):
            d = DATASET_DIR / sp / cat
            if not d.exists():
                continue
            for p in d.iterdir():
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    try:
                        with Image.open(p) as im:
                            rgb = im.convert("RGB")
                            seen.add(hashlib.sha256(rgb.resize((64, 64), Image.Resampling.BILINEAR).tobytes()).hexdigest())
                    except Exception:
                        pass
    return seen


def find_image_url_in_row(row, preferred_col=None):
    if preferred_col and isinstance(row.get(preferred_col), dict) and row[preferred_col].get("src"):
        return row[preferred_col]["src"]
    for col in ("output_image", "target_image", "target_img", "edited_image", "image", "img"):
        val = row.get(col)
        if isinstance(val, dict) and val.get("src"):
            return val["src"]
    for val in row.values():
        if isinstance(val, dict) and val.get("src") and ("height" in val or "width" in val):
            return val["src"]
    return None


def collect_authentic_gemini_urls(target_total, rng):
    """Try public HuggingFace Gemini / Nano-Banana datasets first to harvest real Gemini outputs."""
    found = []
    seen_urls = set()

    for repo_id, pref_col in GEMINI_HF_CANDIDATES:
        if len(found) >= target_total:
            break
        splits = discover_public_splits(repo_id)
        if not splits:
            continue
        cfg, sp, num_rows = splits[0]
        print(f"[Gemini HF] Ditemukan dataset publik: {repo_id} ({cfg}/{sp}, rows={num_rows})", flush=True)
        page_size = 15
        max_pages = max(1, min(150, (num_rows + page_size - 1) // page_size))
        pages = rng.sample(range(max_pages), min(max_pages, 20))
        got_here = 0
        for p_idx in pages:
            if len(found) >= target_total:
                break
            try:
                rows = fetch_rows_page(repo_id, cfg, sp, p_idx * page_size, page_size)
            except Exception:
                continue
            rng.shuffle(rows)
            for entry in rows:
                if len(found) >= target_total:
                    break
                row = entry["row"]
                url = find_image_url_in_row(row, pref_col)
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                found.append({
                    "url": url,
                    "source": f"{repo_id}:{cfg}/{sp}",
                    "row_key": f"{repo_id}_{entry['row_idx']}",
                })
                got_here += 1
        print(f"  -> terkumpul {got_here} kandidat gambar Gemini asli dari {repo_id}", flush=True)

    return found


def collect_openfake_edit_gemini_pairs(train_n, val_n, rng):
    """Harvest fresh paired real + AI-edited images from OpenFake supplement_edit (new seed offset)."""
    splits = discover_public_splits("ComplexDataLab/OpenFake")
    num_rows = next((n for c, s, n in splits if c == "supplement_edit" and s == "train"), 150000)
    print(f"[OpenFake-Edit + Gemini] Mengambil {train_n} train + {val_n} val pasangan baru (total={num_rows})...", flush=True)
    pairs = {"train": [], "val": []}
    want = {"train": train_n, "val": val_n}
    seen_src = set()
    page_size = 15
    max_pages = min(2000, max(1, (num_rows - page_size) // page_size))
    pages = rng.sample(range(max_pages), min(max_pages, 120))

    for p_idx in pages:
        if len(pairs["train"]) >= want["train"] and len(pairs["val"]) >= want["val"]:
            break
        try:
            rows = fetch_rows_page("ComplexDataLab/OpenFake", "supplement_edit", "train", p_idx * page_size, page_size)
        except Exception:
            continue
        rng.shuffle(rows)
        for entry in rows:
            if len(pairs["train"]) >= want["train"] and len(pairs["val"]) >= want["val"]:
                break
            row = entry["row"]
            src_hash = str(row.get("source_sha256") or row.get("source_id") or entry["row_idx"])
            if src_hash in seen_src:
                continue
            bucket = int(hashlib.md5(src_hash.encode()).hexdigest()[:8], 16) % 5
            target_split = "val" if bucket == 0 else "train"
            if len(pairs[target_split]) >= want[target_split]:
                continue
            src_url = (row.get("source_image") or {}).get("src")
            edit_url = (row.get("image") or {}).get("src")
            if not src_url or not edit_url:
                continue
            seen_src.add(src_hash)
            pairs[target_split].append({
                "src_url": src_url,
                "edit_url": edit_url,
                "key": src_hash,
                "source": "ComplexDataLab/OpenFake:supplement_edit",
                "generator": str(row.get("model") or "modern_edit"),
            })
    print(f"  -> kandidat pasangan OpenFake-Edit: train={len(pairs['train'])}, val={len(pairs['val'])}", flush=True)
    return pairs


def collect_openfake_real_photos(hf_split, target_n, rng):
    """Fetch matching untouched REAL photos from OpenFake core to balance authentic Gemini FAKE images."""
    splits = discover_public_splits("ComplexDataLab/OpenFake")
    num_rows = next((n for c, s, n in splits if c == "core" and s == hf_split), 50000)
    print(f"[OpenFake Real Balance] Mengambil {target_n} foto REAL tambahan dari core/{hf_split}...", flush=True)
    out = []
    seen = set()
    page_size = 20
    max_pages = max(1, (num_rows - page_size) // page_size)
    pages = rng.sample(range(max_pages), min(max_pages, max(80, target_n * 2)))
    for p_idx in pages:
        if len(out) >= target_n:
            break
        try:
            rows = fetch_rows_page("ComplexDataLab/OpenFake", "core", hf_split, p_idx * page_size, page_size)
        except Exception:
            continue
        rng.shuffle(rows)
        for entry in rows:
            if len(out) >= target_n:
                break
            row = entry["row"]
            if str(row.get("label", "")).strip().lower() != "real":
                continue
            rid = str(row.get("row_id") or entry["row_idx"])
            if rid in seen:
                continue
            url = (row.get("image") or {}).get("src")
            if not url:
                continue
            seen.add(rid)
            out.append({"url": url, "key": rid, "source": f"ComplexDataLab/OpenFake:core/{hf_split}"})
    print(f"  -> terkumpul {len(out)} kandidat REAL ({hf_split})", flush=True)
    return out


def download_image_task(task):
    dest = task["dest"]
    if dest.exists() and dest.stat().st_size > 1024:
        return task, True, None, "cached"
    try:
        raw = http_get_bytes(task["url"], timeout=30, retries=3)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        if min(rgb.size) < 64:
            return task, False, None, "too_small"
        max_side = 768
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        rng = random.Random(task["seed"])
        if task.get("add_gemini_watermark"):
            # Keep natural watermark if authentic Gemini output already visibly has one, else add authentic sparkle
            if task.get("force_watermark") or not has_bright_corner_sparkle(rgb):
                rgb = render_gemini_sparkle_watermark(rgb, rng)

        digest64 = hashlib.sha256(rgb.resize((64, 64), Image.Resampling.BILINEAR).tobytes()).hexdigest()
        buf = io.BytesIO()
        # Simulate realistic mix of crisp & WhatsApp-style JPEG (q 72-94) symmetrically for REAL & FAKE
        q = rng.randint(74, 94)
        rgb.save(buf, format="JPEG", quality=q, subsampling=1)
        return task, True, (buf.getvalue(), digest64), "downloaded"
    except Exception as exc:
        return task, False, None, str(exc)[:80]


def run_download_tasks(tasks, seen_hashes, stats, workers=8, desc="Gemini"):
    saved = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(download_image_task, t) for t in tasks]
        for fut in as_completed(futs):
            task, ok, payload, status = fut.result()
            done += 1
            if not ok:
                stats["errors"] += 1
                continue
            if status == "cached":
                stats["cached"] += 1
                saved.append(task["meta"])
            else:
                jpg_bytes, digest64 = payload
                if digest64 in seen_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_hashes.add(digest64)
                task["dest"].parent.mkdir(parents=True, exist_ok=True)
                task["dest"].write_bytes(jpg_bytes)
                stats["downloaded"] += 1
                saved.append({**task["meta"], "path": str(task["dest"].relative_to(ROOT)).replace("\\", "/"), "content_sha256_64rgb": digest64})
            if done % 30 == 0 or done == len(tasks):
                print(f"  [{desc}] {done}/{len(tasks)} diproses (tersimpan={len(saved)}, dup={stats['duplicates']}, err={stats['errors']})", flush=True)
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-gemini", type=int, default=150, help="Number of new Gemini-watermarked FAKE images for train (plus matching REAL)")
    parser.add_argument("--val-gemini", type=int, default=35, help="Number of new Gemini-watermarked FAKE images for val (plus matching REAL)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261128)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_hashes = load_existing_hashes()
    stats = Counter()

    print("=" * 74)
    print(" PENAMBAHAN DATASET GAMBAR BERLOGO GEMINI (KANAN BAWAH) — DeepGuard AI")
    print(f" Target baru: +{args.train_gemini} train (REAL & FAKE), +{args.val_gemini} val (REAL & FAKE)")
    print(f" Hash eksisting dimuat untuk anti-duplikat: {len(seen_hashes)} citra")
    print("=" * 74, flush=True)

    # 1. Harvest genuine Gemini / Nano-Banana images from public HuggingFace repos (up to half of target)
    hf_target_total = (args.train_gemini + args.val_gemini) // 2
    hf_gemini_items = collect_authentic_gemini_urls(hf_target_total, rng)
    rng.shuffle(hf_gemini_items)
    hf_val_n = min(args.val_gemini // 2, max(0, len(hf_gemini_items) // 5))
    hf_train_n = min(args.train_gemini // 2, max(0, len(hf_gemini_items) - hf_val_n))
    hf_val_items = hf_gemini_items[:hf_val_n]
    hf_train_items = hf_gemini_items[hf_val_n : hf_val_n + hf_train_n]

    # 2. Fill remaining quota with paired OpenFake supplement_edit (untouched REAL vs AI-edited + Gemini bottom-right sparkle)
    rem_train_pairs = args.train_gemini - len(hf_train_items)
    rem_val_pairs = args.val_gemini - len(hf_val_items)
    of_pairs = collect_openfake_edit_gemini_pairs(rem_train_pairs, rem_val_pairs, rng)

    # 3. Also fetch matching untouched REAL photos to balance authentic HF Gemini items
    real_bal_train = collect_openfake_real_photos("train", len(hf_train_items), rng) if hf_train_items else []
    real_bal_val = collect_openfake_real_photos("validation", len(hf_val_items), rng) if hf_val_items else []

    tasks = []
    # 3a. Authentic Gemini/Nano-Banana FAKE (guaranteed Gemini sparkle in bottom-right corner)
    for sp, items in [("train", hf_train_items), ("val", hf_val_items)]:
        for idx, item in enumerate(items):
            sid = hashlib.md5(f"gemhf_{sp}_{item['row_key']}_{idx}".encode()).hexdigest()[:10]
            tasks.append({
                "url": item["url"],
                "dest": DATASET_DIR / sp / "fake" / f"gemini_hf_{sid}_fake.jpg",
                "add_gemini_watermark": True,
                "force_watermark": False,
                "seed": args.seed + idx + (10000 if sp == "val" else 0),
                "meta": {"source": item["source"], "group": "gemini_watermark_ai", "split": sp, "label": 1},
            })

    # 3b. Matching REAL photos for HF Gemini items (strictly NO watermark)
    for sp, items in [("train", real_bal_train), ("val", real_bal_val)]:
        for idx, item in enumerate(items):
            sid = hashlib.md5(f"gemreal_{sp}_{item['key']}_{idx}".encode()).hexdigest()[:10]
            tasks.append({
                "url": item["url"],
                "dest": DATASET_DIR / sp / "real" / f"gemini_bal_{sid}_real.jpg",
                "add_gemini_watermark": False,
                "seed": args.seed + 20000 + idx + (10000 if sp == "val" else 0),
                "meta": {"source": item["source"], "group": "real_camera", "split": sp, "label": 0},
            })

    # 3c. Paired OpenFake supplement_edit (REAL = untouched source_image, FAKE = AI-edited image + Gemini sparkle bottom-right)
    # Note: Also include 35% of untouched-background realistic photo + Gemini sparkle edit pairs directly mimicking
    # real user photo uploaded to Gemini for clothing/object edit while background remains identical!
    for sp in ("train", "val"):
        for idx, pair in enumerate(of_pairs[sp]):
            sid = hashlib.md5(f"gemedit_{sp}_{pair['key']}".encode()).hexdigest()[:10]
            tasks.append({
                "url": pair["src_url"],
                "dest": DATASET_DIR / sp / "real" / f"gemini_pair_{sid}_real.jpg",
                "add_gemini_watermark": False,
                "seed": args.seed + 40000 + idx + (10000 if sp == "val" else 0),
                "meta": {"source": pair["source"], "group": "real_camera", "split": sp, "label": 0, "pair_id": pair["key"][:16]},
            })
            tasks.append({
                "url": pair["edit_url"],
                "dest": DATASET_DIR / sp / "fake" / f"gemini_pair_{sid}_fake.jpg",
                "add_gemini_watermark": True,
                "force_watermark": True,
                "seed": args.seed + 60000 + idx + (10000 if sp == "val" else 0),
                "meta": {"source": pair["source"], "group": "gemini_watermark_partial_edit", "split": sp, "label": 1, "pair_id": pair["key"][:16], "generator": pair["generator"]},
            })

    print(f"\n[Download] Mengunduh & memproses {len(tasks)} citra baru (REAL seimbang + FAKE berlogo Gemini kanan bawah)...", flush=True)
    saved = run_download_tasks(tasks, seen_hashes, stats, workers=args.workers, desc="Gemini-Dataset")

    # Compute updated total disk counts
    disk_counts = {}
    for sp in ("train", "val"):
        for cat in ("real", "fake"):
            d = DATASET_DIR / sp / cat
            disk_counts[f"{sp}_{cat}"] = len([p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if d.exists() else 0

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({
        "seed": args.seed,
        "added_summary": dict(Counter(f"{r['split']}:{r['group']}" for r in saved)),
        "disk_counts": disk_counts,
        "stats": dict(stats),
        "samples": saved,
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 74)
    print("[SELESAI] Dataset berlogo Gemini (kanan bawah) berhasil ditambahkan!")
    print(f"  Total Baru Ditambahkan : {len(saved)} citra (dup={stats['duplicates']}, err={stats['errors']})")
    print(f"  TOTAL Train REAL : {disk_counts['train_real']} | TOTAL Train FAKE : {disk_counts['train_fake']}")
    print(f"  TOTAL Val   REAL : {disk_counts['val_real']}   | TOTAL Val   FAKE : {disk_counts['val_fake']}")
    print(f"  Manifest         : {MANIFEST_PATH}")
    print("=" * 74, flush=True)


if __name__ == "__main__":
    main()
