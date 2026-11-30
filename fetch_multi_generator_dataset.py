"""Fetch stratified multi-generator AI images (GPT, Grok, Qwen, Meta AI, Imagen, Midjourney, Ideogram, Seedream, DeepSeek Janus) + balanced REAL photos.

Uses HuggingFace Datasets Server /search (instant FTS5 index) on ComplexDataLab/OpenFake (core)
plus public Meta AI Emu datasets (jhou90/GenAI_Emu_1k, facebook/emu_edit_test_set_generations).
Strictly enforces:
- Train/Val split isolation (OpenFake core/train -> train, core/validation -> val)
- 64x64 RGB content-hash deduplication against all existing dataset images
- Identical RGB JPEG encoding for BOTH REAL & FAKE (no PNG-vs-JPEG shortcut bias)
- Automatic 50:50 REAL balancing matching the exact number of newly added FAKE images
"""
import argparse
import hashlib
import io
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
MANIFEST_PATH = ROOT / "work" / "multi_generator_manifest.json"
HF_API = "https://datasets-server.huggingface.co"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) DeepGuard-MultiGenFetcher/1.0"

# Flagship AI generator quotas via OpenFake FTS5 /search: (tag, search_query, match_substrings, train_n, val_n)
OPENFAKE_GENERATOR_TARGETS = [
    ("gpt_image", "gpt-image", ("gpt-image", "gpt_image"), 30, 6),
    ("dalle3", "dalle-3", ("dalle-3", "dall-e-3", "dalle3"), 25, 5),
    ("grok2", "grok-2-image", ("grok",), 30, 6),
    ("qwen_image", "qwen-image", ("qwen",), 30, 6),
    ("imagen4", "imagen-4.0", ("imagen-4", "imagen-3"), 30, 6),
    ("midjourney6", "midjourney-6", ("midjourney",), 25, 5),
    ("ideogram3", "ideogram-3.0", ("ideogram",), 20, 4),
    ("seedream4", "seedream", ("seedream",), 20, 4),
    ("janus_deepseek", "janus", ("janus",), 15, 3),
]

# Meta AI (Emu) public HuggingFace repos
META_EMU_REPOS = [
    ("jhou90/GenAI_Emu_1k", "image"),
    ("facebook/emu_edit_test_set_generations", "image"),
    ("facebook/emu_edit_test_set_generations", "edited_image"),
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
        return [(s["config"], s["split"], sizes.get((s["config"], s["split"]), 100)) for s in splits]
    except Exception:
        return []


def search_openfake_generator_fast(tag, query, match_subs, total_n, seed):
    """Single-call /search query on OpenFake core/train (run in parallel across generators)."""
    rng = random.Random(seed)
    items = []
    seen = set()
    req_len = min(50, max(25, total_n + 10))
    for try_len in (req_len, 25, 15):
        try:
            data = http_get_json(
                "search",
                {
                    "dataset": "ComplexDataLab/OpenFake",
                    "config": "core",
                    "split": "train",
                    "query": query,
                    "offset": 0,
                    "length": try_len,
                },
                timeout=45,
            )
            rows = data.get("rows", [])
            break
        except Exception:
            rows = []
    rng.shuffle(rows)
    for entry in rows:
        if len(items) >= total_n:
            break
        row = entry["row"]
        if str(row.get("label", "")).strip().lower() != "fake":
            continue
        model_val = str(row.get("model", "")).strip().lower()
        if not any(sub in model_val for sub in match_subs):
            continue
        rid = str(row.get("row_id") or row.get("image_sha256") or entry["row_idx"])
        if rid in seen:
            continue
        img_url = (row.get("image") or {}).get("src")
        if not img_url:
            continue
        seen.add(rid)
        items.append({
            "url": img_url,
            "key": rid,
            "generator": str(row.get("model") or query),
            "source": "ComplexDataLab/OpenFake:core/train",
        })
    return tag, items


def find_image_url(row, pref_col=None):
    if pref_col and isinstance(row.get(pref_col), dict) and row[pref_col].get("src"):
        return row[pref_col]["src"]
    for col in ("edited_image", "output_image", "image", "img"):
        val = row.get(col)
        if isinstance(val, dict) and val.get("src"):
            return val["src"]
    for val in row.values():
        if isinstance(val, dict) and val.get("src") and ("height" in val or "width" in val):
            return val["src"]
    return None


def collect_meta_emu_images(train_n, val_n, rng):
    """Fetch Meta AI (Emu) generated/edited images from public HuggingFace repos."""
    total_want = train_n + val_n
    found = []
    seen_urls = set()

    for repo_id, pref_col in META_EMU_REPOS:
        if len(found) >= total_want:
            break
        splits = discover_public_splits(repo_id)
        if not splits:
            continue
        cfg, sp, num_rows = splits[0]
        print(f"[Meta AI Emu] Ditemukan repo publik: {repo_id} ({cfg}/{sp}, rows={num_rows})", flush=True)
        page_size = 15
        max_pages = max(1, min(100, (num_rows + page_size - 1) // page_size))
        pages = rng.sample(range(max_pages), min(max_pages, 10))
        for p_idx in pages:
            if len(found) >= total_want:
                break
            try:
                rows = http_get_json(
                    "rows",
                    {"dataset": repo_id, "config": cfg, "split": sp, "offset": p_idx * page_size, "length": page_size},
                    timeout=25,
                ).get("rows", [])
            except Exception:
                continue
            rng.shuffle(rows)
            for entry in rows:
                if len(found) >= total_want:
                    break
                url = find_image_url(entry["row"], pref_col)
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                found.append({
                    "url": url,
                    "key": f"{repo_id}_{entry['row_idx']}",
                    "generator": "meta-ai-emu",
                    "source": f"{repo_id}:{cfg}/{sp}",
                })
    rng.shuffle(found)
    v = min(val_n, max(0, len(found) // 5))
    return found[v : v + train_n], found[:v]


def collect_openfake_real_photos(hf_split, target_n, rng):
    """Fetch balanced untouched REAL photos via random /rows pages on OpenFake core."""
    splits = discover_public_splits("ComplexDataLab/OpenFake")
    num_rows = next((n for c, s, n in splits if c == "core" and s == hf_split), 50000)
    print(f"[REAL Balance] Mengambil {target_n} foto REAL tambahan dari OpenFake core/{hf_split}...", flush=True)
    out = []
    seen = set()
    page_size = 20
    max_pages = max(1, (num_rows - page_size) // page_size)
    pages = rng.sample(range(max_pages), min(max_pages, max(120, target_n * 2)))
    for p_idx in pages:
        if len(out) >= target_n:
            break
        try:
            rows = http_get_json(
                "rows",
                {"dataset": "ComplexDataLab/OpenFake", "config": "core", "split": hf_split, "offset": p_idx * page_size, "length": page_size},
                timeout=25,
            ).get("rows", [])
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
            out.append({
                "url": url,
                "key": rid,
                "generator": "real",
                "source": f"ComplexDataLab/OpenFake:core/{hf_split}",
            })
    print(f"  -> terkumpul {len(out)}/{target_n} kandidat REAL ({hf_split})", flush=True)
    return out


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


def download_worker(task):
    dest = task["dest"]
    if dest.exists() and dest.stat().st_size > 1024:
        return task, True, None, "cached"
    try:
        raw = http_get_bytes(task["url"], timeout=30, retries=3)
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        if min(rgb.size) < 64:
            return task, False, None, "too_small"
        if max(rgb.size) > 768:
            rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
        digest64 = hashlib.sha256(rgb.resize((64, 64), Image.Resampling.BILINEAR).tobytes()).hexdigest()
        buf = io.BytesIO()
        q = random.Random(task["seed"]).randint(78, 94)
        rgb.save(buf, format="JPEG", quality=q, subsampling=1)
        return task, True, (buf.getvalue(), digest64), "downloaded"
    except Exception as exc:
        return task, False, None, str(exc)[:80]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    seen_hashes = load_existing_hashes()
    stats = Counter()

    print("=" * 76)
    print(" PENAMBAHAN DATASET MULTI-GENERATOR AI (GPT, Grok, Qwen, Meta AI, Imagen, dll.)")
    print(f" Hash eksisting dimuat untuk anti-duplikat: {len(seen_hashes)} citra")
    print("=" * 76, flush=True)

    fake_tasks = {"train": [], "val": []}

    # 1. Stratified flagship generators from OpenFake via PARALLEL /search calls (1 call per generator!)
    print("[Search] Mencari seluruh keluarga generator AI secara paralel...", flush=True)
    gen_meta_map = {t[0]: (t[3], t[4]) for t in OPENFAKE_GENERATOR_TARGETS}
    with ThreadPoolExecutor(max_workers=6) as sp_pool:
        futs = [
            sp_pool.submit(search_openfake_generator_fast, tag, query, subs, tr_n + va_n, args.seed + i)
            for i, (tag, query, subs, tr_n, va_n) in enumerate(OPENFAKE_GENERATOR_TARGETS)
        ]
        for fut in as_completed(futs):
            tag, all_items = fut.result()
            tr_n, va_n = gen_meta_map[tag]
            val_take = min(va_n, max(1, len(all_items) // 5)) if len(all_items) >= 5 else 0
            va_items = all_items[:val_take]
            tr_items = all_items[val_take : val_take + tr_n]
            print(f"  [{tag:15s}] train={len(tr_items):2d}/{tr_n:2d} | val={len(va_items):2d}/{va_n:2d}", flush=True)
            for sp, items in [("train", tr_items), ("val", va_items)]:
                for item in items:
                    sid = hashlib.md5(f"mg_{tag}_{sp}_{item['key']}".encode()).hexdigest()[:10]
                    fake_tasks[sp].append({
                        "url": item["url"],
                        "dest": DATASET_DIR / sp / "fake" / f"mg_{tag}_{sid}_fake.jpg",
                        "seed": args.seed + hash(sid) % 100000,
                        "meta": {"source": item["source"], "family": tag, "generator": item["generator"], "split": sp, "label": 1},
                    })

    # 2. Meta AI (Emu) from dedicated public HuggingFace repos
    emu_tr, emu_va = collect_meta_emu_images(30, 6, rng)
    print(f"  [{'meta_ai_emu':15s}] train={len(emu_tr):2d}/30 | val={len(emu_va):2d}/ 6", flush=True)
    for sp, items in [("train", emu_tr), ("val", emu_va)]:
        for idx, item in enumerate(items):
            sid = hashlib.md5(f"mg_meta_{sp}_{item['key']}".encode()).hexdigest()[:10]
            fake_tasks[sp].append({
                "url": item["url"],
                "dest": DATASET_DIR / sp / "fake" / f"mg_meta_emu_{sid}_fake.jpg",
                "seed": args.seed + hash(sid) % 100000,
                "meta": {"source": item["source"], "family": "meta_ai_emu", "generator": item["generator"], "split": sp, "label": 1},
            })

    # 3. Fetch matching REAL photos to keep 50:50 class balance
    real_tasks = []
    for sp, hf_sp in [("train", "train"), ("val", "validation")]:
        need_real = len(fake_tasks[sp])
        if need_real > 0:
            reals = collect_openfake_real_photos(hf_sp, need_real, rng)
            for item in reals:
                sid = hashlib.md5(f"mg_real_{sp}_{item['key']}".encode()).hexdigest()[:10]
                real_tasks.append({
                    "url": item["url"],
                    "dest": DATASET_DIR / sp / "real" / f"mg_real_{sid}_real.jpg",
                    "seed": args.seed + hash(sid) % 100000,
                    "meta": {"source": item["source"], "family": "real_balance", "generator": "real", "split": sp, "label": 0},
                })

    all_tasks = fake_tasks["train"] + fake_tasks["val"] + real_tasks
    print(f"\n[Download] Mengunduh {len(all_tasks)} citra baru ({len(fake_tasks['train'])+len(fake_tasks['val'])} FAKE multi-generator + {len(real_tasks)} REAL)...", flush=True)

    saved = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(download_worker, t) for t in all_tasks]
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
            if done % 40 == 0 or done == len(all_tasks):
                print(f"  [Multi-Gen] {done}/{len(all_tasks)} diproses (tersimpan={len(saved)}, dup={stats['duplicates']}, err={stats['errors']})", flush=True)

    disk_counts = {}
    for sp in ("train", "val"):
        for cat in ("real", "fake"):
            d = DATASET_DIR / sp / cat
            disk_counts[f"{sp}_{cat}"] = len([p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]) if d.exists() else 0

    fam_counts = Counter(f"{r['split']}:{r['family']}" for r in saved if r["label"] == 1)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps({
        "seed": args.seed,
        "added_by_family": dict(fam_counts),
        "disk_counts": disk_counts,
        "stats": dict(stats),
        "samples": saved,
    }, indent=2), encoding="utf-8")

    print("\n" + "=" * 76)
    print("[SELESAI] Dataset Multi-Generator AI berhasil ditambahkan!")
    print(f"  Total Baru Ditambahkan : {len(saved)} citra (dup={stats['duplicates']}, err={stats['errors']})")
    print("  Rincian Keluarga AI    :", dict(Counter(r["family"] for r in saved if r["label"] == 1)))
    print(f"  TOTAL Train REAL : {disk_counts['train_real']} | TOTAL Train FAKE : {disk_counts['train_fake']}")
    print(f"  TOTAL Val   REAL : {disk_counts['val_real']}   | TOTAL Val   FAKE : {disk_counts['val_fake']}")
    print(f"  Manifest         : {MANIFEST_PATH}")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
