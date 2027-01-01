from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 80_000_000

TRAINING_DIR = Path(__file__).resolve().parent
CLEAN_DIR = TRAINING_DIR / "dataset_clean"
BENCH_DIR = TRAINING_DIR / "dataset_bench"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
LABELS = ("skip", "suspicious", "collect")


def resize_longest(img: Image.Image, max_side: int = 448) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BICUBIC)
    return img


def pick_gif_frame(img: Image.Image) -> Image.Image:
    n_frames = getattr(img, "n_frames", 1)
    if n_frames > 1:
        try:
            img.seek(n_frames // 2)
        except EOFError:
            img.seek(0)
    return img.copy()


def extract_video_frames(video_path: Path, max_frames: int = 4) -> list[Image.Image]:
    frames: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as tmp:
        out_pat = str(Path(tmp) / "f_%03d.jpg")
        # Sample ~1 fps, max 16s, then pick evenly spaced up to max_frames
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-t",
            "16",
            "-vf",
            "fps=1",
            "-q:v",
            "3",
            out_pat,
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0:
            return frames
        cand = sorted(Path(tmp).glob("f_*.jpg"))
        if not cand:
            return frames
        if len(cand) > max_frames:
            idxs = [int(round(i * (len(cand) - 1) / (max_frames - 1))) for i in range(max_frames)]
            cand = [cand[i] for i in idxs]
        for fp in cand:
            try:
                with Image.open(fp) as im:
                    im.load()
                    frames.append(im.copy())
            except Exception:
                continue
    return frames


def process_one(task: tuple[Path, str, str, Path, int, int]) -> tuple[str, str, int, str | None]:
    src, split, label, out_root, max_side, video_frames = task
    out_dir = out_root / split / label
    stem = src.stem[:20]
    ext = src.suffix.lower()
    saved = 0
    try:
        if ext in VIDEO_EXTS:
            frames = extract_video_frames(src, max_frames=video_frames)
            for idx, frame in enumerate(frames):
                im = resize_longest(frame, max_side)
                dst = out_dir / f"{stem}_v{idx:02d}.jpg"
                im.save(dst, format="JPEG", quality=95)
                saved += 1
        else:
            with Image.open(src) as raw:
                im = pick_gif_frame(raw) if ext == ".gif" else raw
                im = resize_longest(im, max_side)
                dst = out_dir / f"{stem}.jpg"
                im.save(dst, format="JPEG", quality=95)
                saved = 1
        return split, label, saved, None
    except Exception as exc:
        return split, label, 0, f"{src}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess dataset_clean into unified train/val/test benchmark split")
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument("--out-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-side", type=int, default=448)
    parser.add_argument("--video-frames", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    for split in ("train", "val", "test"):
        for lbl in LABELS:
            (args.out_dir / split / lbl).mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    tasks: list[tuple[Path, str, str, Path, int, int]] = []
    source_counts: dict[str, dict[str, int]] = {s: {l: 0 for l in LABELS} for s in ("train", "val", "test")}

    for lbl in LABELS:
        cls_dir = args.clean_dir / lbl
        if not cls_dir.is_dir():
            continue
        files = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (IMAGE_EXTS | VIDEO_EXTS)
        )
        rng.shuffle(files)
        n = len(files)
        n_test = int(round(n * args.test_ratio))
        n_val = int(round(n * args.val_ratio))
        test_files = files[:n_test]
        val_files = files[n_test : n_test + n_val]
        train_files = files[n_test + n_val :]
        for split, flist in (("train", train_files), ("val", val_files), ("test", test_files)):
            source_counts[split][lbl] = len(flist)
            for fp in flist:
                tasks.append((fp, split, lbl, args.out_dir, args.max_side, args.video_frames))

    t0 = time.time()
    frame_counts: dict[str, dict[str, int]] = {s: {l: 0 for l in LABELS} for s in ("train", "val", "test")}
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (split, lbl, saved, err) in enumerate(pool.map(process_one, tasks), 1):
            frame_counts[split][lbl] += saved
            if err:
                errors.append(err)
            if i % 1000 == 0 or i == len(tasks):
                print(f"[prep] {i}/{len(tasks)} sources processed in {time.time()-t0:.1f}s (errors: {len(errors)})", flush=True)

    report = {
        "clean_dir": str(args.clean_dir),
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "max_side": args.max_side,
        "video_frames": args.video_frames,
        "source_counts": source_counts,
        "frame_counts": frame_counts,
        "error_count": len(errors),
        "errors": errors[:50],
    }
    (args.out_dir / "split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SPLIT REPORT ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
