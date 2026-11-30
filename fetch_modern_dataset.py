"""Fetch balanced modern AI + Partial AI-Edited datasets (Dataset A & B) for DeepGuard AI.

Dataset A (Partial AI-Editing — background intact, subject/object edited by AI):
  1. osunlp/MagicBrush (strictly turn_index == 1: source_img -> REAL, target_img -> FAKE)
  2. ComplexDataLab/OpenFake (config='supplement_edit': source_image -> REAL, image -> FAKE)

Dataset B (Modern 2025-2026 Full Generative AI vs Real Photos):
  3. ComplexDataLab/OpenFake (config='core': label=='real' -> REAL, label=='fake' -> FAKE)

Design guarantees:
- Zero extra pip dependencies (uses Python stdlib + Pillow via HuggingFace Datasets Server API).
- Zero data leakage: paired real/edited images are strictly kept inside the same split
  (MagicBrush train->train, dev->val; OpenFake core train->train, validation->val;
  OpenFake supplement_edit grouped by source_sha256).
- Zero format-shortcut bias: both REAL and FAKE images are stored identically (RGB JPEG q=92,
  max side 768 px) so CNNs cannot cheat on PNG-vs-JPEG compression artifacts.
- Deduplicated via 64x64 RGB content SHA-256 across all splits.
- Small page requests (15-20 rows) prevent HuggingFace datasets-server 500 timeouts on large images.
"""
import argparse
import hashlib
import io
import json
import random
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MANIFEST_PATH = ROOT / "work" / "modern_ab_manifest.json"
HF_API = "https://datasets-server.huggingface.co"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DeepGuard-DatasetFetcher/1.1"

PRESETS = {
    # Quick: 400 train + 100 val = 500 images (~25-40 MB). Ideal for fast CPU training in Admin Portal.
    "quick": {
        "train_magicbrush_pairs": 50,      # 50 real + 50 fake (partial edit)
        "train_openfake_edit_pairs": 50,   # 50 real + 50 fake (2025/2026 partial edit)
        "train_openfake_core_each": 100,   # 100 real + 100 fake (modern generators)
        "val_magicbrush_pairs": 15,        # 15 real + 15 fake
        "val_openfake_edit_pairs": 10,     # 10 real + 10 fake
        "val_openfake_core_each": 25,      # 25 real + 25 fake
    },
    # Medium: 1,600 train + 400 val = 2,000 images (~120-160 MB).
    "medium": {
        "train_magicbrush_pairs": 200,
        "train_openfake_edit_pairs": 200,
        "train_openfake_core_each": 400,
        "val_magicbrush_pairs": 50,
        "val_openfake_edit_pairs": 50,
        "val_openfake_core_each": 100,
    },
    # Large: 4,000 train + 800 val = 4,800 images.
    "large": {
        "train_magicbrush_pairs": 500,
        "train_openfake_edit_pairs": 500,
        "train_openfake_core_each": 1000,
        "val_magicbrush_pairs": 100,
        "val_openfake_edit_pairs": 100,
        "val_openfake_core_each": 200,
    },
}


def http_get_bytes(url, timeout=30, retries=3):
    last_exc = None
    for attempt in range(retries):
        try:
            req = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (HTTPError, URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if isinstance(exc, HTTPError) and exc.code in (400, 404, 422):
                raise
            wait = min(6.0, 1.2 * (attempt + 1))
            if isinstance(exc, HTTPError) and exc.code == 429:
                wait = min(12.0, 3.0 * (attempt + 1))
            time.sleep(wait)
    raise last_exc


def http_get_json(endpoint, params, timeout=35):
    url = f"{HF_API}/{endpoint}?{urlencode(params)}"
    raw = http_get_bytes(url, timeout=timeout, retries=3)
    return json.loads(raw.decode("utf-8"))


def get_split_num_rows(dataset, config, split):
    try:
        data = http_get_json("size", {"dataset": dataset})
        for s in data.get("size", {}).get("splits", []):
            if s.get("config") == config and s.get("split") == split:
                return int(s.get("num_rows", 1000))
    except Exception:
        pass
    return 1000


def fetch_rows_page(dataset, config, split, offset, length=15, where=None):
    """Fetch a bounded page; automatically retry with smaller length if server hits 500/502."""
    for try_len in (length, max(5, length // 2)):
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": int(offset),
            "length": int(try_len),
        }
        try:
            if where:
                params["where"] = where
                return http_get_json("filter", params)["rows"]
            return http_get_json("rows", params)["rows"]
        except HTTPError as exc:
            if exc.code in (500, 502, 503, 504) and try_len > 5:
                continue
            raise
    return []


def download_and_normalize_image(img_url, max_side=768):
    raw = http_get_bytes(img_url, timeout=30, retries=3)
    with Image.open(io.BytesIO(raw)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if min(rgb.size) < 64:
            return None, None
        if max(rgb.size) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        digest64 = hashlib.sha256(rgb.resize((64, 64), Image.Resampling.BILINEAR).tobytes()).hexdigest()
        buf = io.BytesIO()
        # Identical RGB JPEG encoding for BOTH real & fake removes PNG-vs-JPEG shortcut bias
        rgb.save(buf, format="JPEG", quality=92, subsampling=1)
        return buf.getvalue(), digest64


def save_image_task(task):
    """Worker to download one image and return normalized JPEG bytes + content hash."""
    url = task["url"]
    dest = task["dest"]
    if dest.exists() and dest.stat().st_size > 1024:
        try:
            with Image.open(dest) as im:
                rgb = im.convert("RGB")
                digest64 = hashlib.sha256(rgb.resize((64, 64), Image.Resampling.BILINEAR).tobytes()).hexdigest()
            return task, True, digest64, "cached"
        except Exception:
            dest.unlink(missing_ok=True)
    try:
        jpg_bytes, digest64 = download_and_normalize_image(url)
        if jpg_bytes is None:
            return task, False, None, "too_small"
        return task, True, (jpg_bytes, digest64), "downloaded"
    except Exception as exc:
        return task, False, None, str(exc)[:80]


def execute_tasks(tasks, seen_hashes, stats, workers=8, label_desc="batch"):
    if not tasks:
        return []
    saved_records = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(save_image_task, t) for t in tasks]
        for fut in as_completed(futures):
            task, ok, payload, status = fut.result()
            done += 1
            if not ok:
                stats["errors"] += 1
                continue
            if status == "cached":
                digest64 = payload
                seen_hashes.add(digest64)
                stats["cached"] += 1
                saved_records.append({**task["meta"], "path": str(task["dest"].relative_to(ROOT)).replace("\\", "/"), "content_sha256_64rgb": digest64})
            else:
                jpg_bytes, digest64 = payload
                if digest64 in seen_hashes:
                    stats["duplicates"] += 1
                    continue
                seen_hashes.add(digest64)
                task["dest"].parent.mkdir(parents=True, exist_ok=True)
                task["dest"].write_bytes(jpg_bytes)
                stats["downloaded"] += 1
                saved_records.append({**task["meta"], "path": str(task["dest"].relative_to(ROOT)).replace("\\", "/"), "content_sha256_64rgb": digest64})
            if done % 30 == 0 or done == len(tasks):
                print(f"  [{label_desc}] {done}/{len(tasks)} diproses (tersimpan={len(saved_records)}, dup={stats['duplicates']}, err={stats['errors']})", flush=True)
    return saved_records


def collect_magicbrush_pairs(hf_split, target_split, target_pairs, rng):
    """Dataset A1: osunlp/MagicBrush (strictly turn_index == 1 for untouched real source + partial AI edit)."""
    total = get_split_num_rows("osunlp/MagicBrush", "default", hf_split)
    print(f"[Dataset A1] osunlp/MagicBrush ({hf_split}, total={total}) -> target {target_pairs} pasang ({target_split})...", flush=True)
    tasks = []
    seen_img_ids = set()
    page_size = 15
    max_pages = max(1, (total + page_size - 1) // page_size)
    page_indices = list(range(max_pages))
    rng.shuffle(page_indices)

    pairs_collected = 0
    consecutive_errors = 0
    for p_idx in page_indices:
        if pairs_collected >= target_pairs or consecutive_errors >= 12:
            break
        offset = p_idx * page_size
        try:
            rows = fetch_rows_page("osunlp/MagicBrush", "default", hf_split, offset, min(page_size, total - offset))
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(f"  [Warn] MagicBrush offset={offset}: {exc}", flush=True)
            continue
        rng.shuffle(rows)
        for entry in rows:
            if pairs_collected >= target_pairs:
                break
            row = entry["row"]
            try:
                turn_idx = int(row.get("turn_index", 0))
            except Exception:
                continue
            if turn_idx != 1:
                continue
            img_id = str(row.get("img_id", entry["row_idx"]))
            if img_id in seen_img_ids:
                continue
            src_url = (row.get("source_img") or {}).get("src")
            tgt_url = (row.get("target_img") or {}).get("src")
            if not src_url or not tgt_url:
                continue
            seen_img_ids.add(img_id)
            pairs_collected += 1
            safe_id = hashlib.md5(f"mb_{hf_split}_{img_id}".encode()).hexdigest()[:10]
            tasks.append({
                "url": src_url,
                "dest": DATASET_DIR / target_split / "real" / f"mb_{safe_id}_real.jpg",
                "meta": {"source": "osunlp/MagicBrush", "group": "real_camera", "split": target_split, "label": 0, "pair_id": img_id},
            })
            tasks.append({
                "url": tgt_url,
                "dest": DATASET_DIR / target_split / "fake" / f"mb_{safe_id}_edit.jpg",
                "meta": {"source": "osunlp/MagicBrush", "group": "partial_ai_edited", "split": target_split, "label": 1, "pair_id": img_id, "instruction": str(row.get("instruction", ""))[:120]},
            })
    print(f"  [Dataset A1] MagicBrush ({target_split}): terkumpul {pairs_collected}/{target_pairs} pasang", flush=True)
    return tasks


def collect_openfake_edit_pairs(train_pairs, val_pairs, rng):
    """Dataset A2: ComplexDataLab/OpenFake (supplement_edit) paired 2025/2026 AI edits grouped by source_sha256."""
    total = get_split_num_rows("ComplexDataLab/OpenFake", "supplement_edit", "train")
    print(f"[Dataset A2] ComplexDataLab/OpenFake (supplement_edit, total={total}) -> target {train_pairs} train + {val_pairs} val pasang...", flush=True)
    tasks = []
    seen_sources = set()
    got = {"train": 0, "val": 0}
    want = {"train": train_pairs, "val": val_pairs}
    page_size = 15
    max_pages = min(600, max(1, (total + page_size - 1) // page_size))
    page_indices = list(range(max_pages))
    rng.shuffle(page_indices)

    consecutive_errors = 0
    for p_idx in page_indices:
        if (got["train"] >= want["train"] and got["val"] >= want["val"]) or consecutive_errors >= 12:
            break
        offset = p_idx * page_size
        try:
            rows = fetch_rows_page("ComplexDataLab/OpenFake", "supplement_edit", "train", offset, min(page_size, total - offset))
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(f"  [Warn] OpenFake-Edit offset={offset}: {exc}", flush=True)
            continue
        rng.shuffle(rows)
        for entry in rows:
            if got["train"] >= want["train"] and got["val"] >= want["val"]:
                break
            row = entry["row"]
            src_hash = str(row.get("source_sha256") or row.get("source_id") or entry["row_idx"])
            if src_hash in seen_sources:
                continue
            bucket = int(hashlib.md5(src_hash.encode()).hexdigest()[:8], 16) % 5
            target_split = "val" if bucket == 0 else "train"
            if got[target_split] >= want[target_split]:
                continue
            src_url = (row.get("source_image") or {}).get("src")
            edit_url = (row.get("image") or {}).get("src")
            if not src_url or not edit_url:
                continue
            seen_sources.add(src_hash)
            got[target_split] += 1
            safe_id = hashlib.md5(f"ofedit_{src_hash}".encode()).hexdigest()[:10]
            model_name = str(row.get("model") or "unknown")
            tasks.append({
                "url": src_url,
                "dest": DATASET_DIR / target_split / "real" / f"ofedit_{safe_id}_real.jpg",
                "meta": {"source": "ComplexDataLab/OpenFake:supplement_edit", "group": "real_camera", "split": target_split, "label": 0, "pair_id": src_hash[:16]},
            })
            tasks.append({
                "url": edit_url,
                "dest": DATASET_DIR / target_split / "fake" / f"ofedit_{safe_id}_edit.jpg",
                "meta": {"source": "ComplexDataLab/OpenFake:supplement_edit", "group": "partial_ai_edited", "split": target_split, "label": 1, "pair_id": src_hash[:16], "generator": model_name},
            })
    print(f"  [Dataset A2] OpenFake-Edit: terkumpul train={got['train']}/{want['train']}, val={got['val']}/{want['val']} pasang", flush=True)
    return tasks


def collect_openfake_core(hf_split, target_split, target_each, rng):
    """Dataset B: ComplexDataLab/OpenFake (core) modern 2025-2026 Full Generative AI vs Real photos.

    Uses direct /rows sampling across evenly spread random offsets over the entire split
    (fast O(1) parquet page lookups; avoids slow server-side /filter scans over 2.3M rows).
    """
    total = get_split_num_rows("ComplexDataLab/OpenFake", "core", hf_split)
    print(f"[Dataset B] ComplexDataLab/OpenFake (core/{hf_split}, total={total}) -> target {target_each} REAL + {target_each} FAKE ({target_split})...", flush=True)
    tasks = []
    seen_ids = set()
    got = {"real": 0, "fake": 0}
    page_size = 20
    max_pages = max(1, (total - page_size) // page_size)
    # Sample diverse pages across the full split range [0, total) to capture both real & diverse 2025/2026 generators
    sample_count = min(max_pages, max(120, target_each * 4))
    page_indices = rng.sample(range(max_pages), sample_count)

    consecutive_errors = 0
    for p_idx in page_indices:
        if (got["real"] >= target_each and got["fake"] >= target_each) or consecutive_errors >= 12:
            break
        offset = p_idx * page_size
        try:
            rows = fetch_rows_page("ComplexDataLab/OpenFake", "core", hf_split, offset, page_size)
            consecutive_errors = 0
        except Exception as exc:
            consecutive_errors += 1
            print(f"  [Warn] OpenFake-Core offset={offset}: {exc}", flush=True)
            continue
        if not rows:
            continue
        rng.shuffle(rows)
        for entry in rows:
            if got["real"] >= target_each and got["fake"] >= target_each:
                break
            row = entry["row"]
            lbl_str = str(row.get("label", "")).strip().lower()
            if lbl_str not in ("real", "fake"):
                continue
            if got[lbl_str] >= target_each:
                continue
            row_id = str(row.get("row_id") or row.get("image_sha256") or entry["row_idx"])
            if row_id in seen_ids:
                continue
            img_url = (row.get("image") or {}).get("src")
            if not img_url:
                continue
            seen_ids.add(row_id)
            got[lbl_str] += 1
            lbl_int = 0 if lbl_str == "real" else 1
            folder = lbl_str
            group_name = "real_camera" if lbl_int == 0 else "full_ai_modern"
            safe_id = hashlib.md5(f"ofcore_{hf_split}_{row_id}".encode()).hexdigest()[:10]
            gen_name = str(row.get("model") or ("real" if lbl_int == 0 else "modern_ai"))
            tasks.append({
                "url": img_url,
                "dest": DATASET_DIR / target_split / folder / f"ofcore_{safe_id}_{folder}.jpg",
                "meta": {
                    "source": f"ComplexDataLab/OpenFake:core/{hf_split}",
                    "group": group_name,
                    "split": target_split,
                    "label": lbl_int,
                    "generator": gen_name,
                },
            })
    print(f"  [Dataset B] {target_split}: disiapkan REAL={got['real']}/{target_each}, FAKE={got['fake']}/{target_each}", flush=True)
    return tasks


def create_demo_zip(output_zip, max_per_class=100):
    """Create a ready-to-upload .zip archive (<60 MB, <=200 imgs) for live Admin Portal ZIP import demo."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    added = {"real": 0, "fake": 0}
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cat in ("real", "fake"):
            src_dir = DATASET_DIR / "train" / cat
            if not src_dir.exists():
                continue
            files = sorted([p for p in src_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
            for p in files[:max_per_class]:
                zf.write(p, arcname=f"{cat}/{p.name}")
                added[cat] += 1
    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"[ZIP Demo] Tersimpan di {output_zip} ({added['real']} REAL + {added['fake']} FAKE, {size_mb:.1f} MB)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="quick",
                        help="quick=500 imgs (~35 MB), medium=2000 imgs, large=4800 imgs")
    parser.add_argument("--workers", type=int, default=8, help="Parallel image download threads")
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--make-zip", action="store_true",
                        help="Also package up to 200 images into work/dataset_demo_admin_AB.zip for Admin ZIP demo")
    args = parser.parse_args()

    cfg = PRESETS[args.preset]
    rng = random.Random(args.seed)
    seen_hashes = set()
    stats = Counter()
    all_records = []

    print("=" * 72)
    print(f" PENGUNDUH DATASET MODERN A + B (DeepGuard AI) — Preset: {args.preset.upper()}")
    print("  A1: osunlp/MagicBrush (Partial AI-Edit, background tetap utuh)")
    print("  A2: ComplexDataLab/OpenFake supplement_edit (Edit AI 2025/2026)")
    print("  B : ComplexDataLab/OpenFake core (Generator Modern 2025/2026 vs Real)")
    print("=" * 72, flush=True)

    # 1. Dataset A1: MagicBrush (train -> train, dev -> val)
    t_mb_tr = collect_magicbrush_pairs("train", "train", cfg["train_magicbrush_pairs"], rng)
    t_mb_va = collect_magicbrush_pairs("dev", "val", cfg["val_magicbrush_pairs"], rng)
    all_records.extend(execute_tasks(t_mb_tr + t_mb_va, seen_hashes, stats, workers=args.workers, label_desc="MagicBrush"))

    # 2. Dataset A2: OpenFake supplement_edit (grouped by source_sha256)
    t_ofe = collect_openfake_edit_pairs(cfg["train_openfake_edit_pairs"], cfg["val_openfake_edit_pairs"], rng)
    all_records.extend(execute_tasks(t_ofe, seen_hashes, stats, workers=args.workers, label_desc="OpenFake-Edit"))

    # 3. Dataset B: OpenFake core (train -> train, validation -> val)
    t_ofc_tr = collect_openfake_core("train", "train", cfg["train_openfake_core_each"], rng)
    t_ofc_va = collect_openfake_core("validation", "val", cfg["val_openfake_core_each"], rng)
    all_records.extend(execute_tasks(t_ofc_tr + t_ofc_va, seen_hashes, stats, workers=args.workers, label_desc="OpenFake-Core"))

    # Summary counts on disk
    disk_counts = {}
    for sp in ("train", "val"):
        for cat in ("real", "fake"):
            d = DATASET_DIR / sp / cat
            disk_counts[f"{sp}_{cat}"] = len([p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if d.exists() else 0

    group_counts = Counter(f"{r['split']}:{r['group']}" for r in all_records)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({
        "preset": args.preset,
        "seed": args.seed,
        "datasets": [
            "osunlp/MagicBrush (turn_index==1 paired partial AI-edits)",
            "ComplexDataLab/OpenFake (config=supplement_edit paired 2025/2026 edits)",
            "ComplexDataLab/OpenFake (config=core modern 2025/2026 generators vs real)",
        ],
        "disk_counts": disk_counts,
        "group_counts": dict(group_counts),
        "stats": dict(stats),
        "samples": all_records,
    }, indent=2), encoding="utf-8")

    if args.make_zip:
        create_demo_zip(ROOT / "work" / "dataset_demo_admin_AB.zip", max_per_class=100)

    print("\n" + "=" * 72)
    print("[SELESAI] Dataset siap digunakan di Portal Admin (/admin -> Tab 2 & Tab 3)!")
    print(f"  Train REAL : {disk_counts['train_real']} | Train FAKE : {disk_counts['train_fake']}")
    print(f"  Val   REAL : {disk_counts['val_real']}   | Val   FAKE : {disk_counts['val_fake']}")
    print(f"  Manifest   : {MANIFEST_PATH}")
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
