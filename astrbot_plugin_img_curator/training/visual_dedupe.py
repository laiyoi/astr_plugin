from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = 80_000_000

TRAINING_DIR = Path(__file__).resolve().parent
PROD_DIR = TRAINING_DIR / "dataset_prod_raw"
LOCAL_RAW_DIR = TRAINING_DIR / "dataset_raw"
WORK_DIR = TRAINING_DIR / "dedupe_work"
CLEAN_DIR = TRAINING_DIR / "dataset_clean"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
VALID_LABELS = ("collect", "skip", "suspicious")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def pick_gif_nonblank_frame(img: Image.Image, min_std: float = 12.0) -> Image.Image:
    """Pick a non-blank middle frame for animated GIFs to avoid black/white first-frame collisions."""
    n_frames = int(getattr(img, "n_frames", 1) or 1)
    if n_frames <= 1:
        return img
    candidates = []
    for idx in (n_frames // 2, n_frames // 3, (2 * n_frames) // 3, n_frames // 4, (3 * n_frames) // 4, 0):
        idx = max(0, min(n_frames - 1, idx))
        if idx not in candidates:
            candidates.append(idx)
    best_frame: Image.Image | None = None
    best_std = -1.0
    for idx in candidates:
        try:
            img.seek(idx)
            frame = img.convert("RGB")
            gray = np.asarray(frame.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
            std = float(gray.std())
            if std >= min_std:
                return frame
            if std > best_std:
                best_std = std
                best_frame = frame
        except EOFError:
            continue
    return best_frame if best_frame is not None else img.convert("RGB")


def letterbox_rgb(img: Image.Image, size: int = 224) -> Image.Image:
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (size, size), (124, 116, 104))
    scale = size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (size, size), (124, 116, 104))
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def resolve_prod_path(remote_path: str | None, prod_dir: Path) -> Path | None:
    if not remote_path:
        return None
    norm = remote_path.replace("\\", "/")
    for folder in ("images/", "pending/", "skip/"):
        idx = norm.rfind(folder)
        if idx != -1:
            rel = norm[idx:]
            cand = prod_dir / rel
            if cand.is_file():
                return cand
    return None


def load_prod_items(prod_dir: Path) -> list[dict[str, Any]]:
    db_path = prod_dir / "state.sqlite3"
    if not db_path.is_file():
        print(f"[warn] prod db not found: {db_path}")
        return []
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """
        SELECT id, sha256, status, top_group, review_label, source_type,
               score, sender_id, sender_name, group_id, group_name,
               stored_path, poster_path, created_at, reviewed_at
        FROM images
        ORDER BY created_at DESC
        """
    ).fetchall()
    con.close()

    items: list[dict[str, Any]] = []
    missing = 0
    for r in rows:
        label = (r["review_label"] or "").strip() or (r["top_group"] or "").strip()
        if label not in VALID_LABELS:
            continue
        media_path = resolve_prod_path(r["stored_path"], prod_dir)
        if media_path is None:
            missing += 1
            continue
        is_video = (r["source_type"] == "video") or (media_path.suffix.lower() in VIDEO_EXTS)
        visual_path = media_path
        if is_video:
            poster = resolve_prod_path(r["poster_path"], prod_dir)
            if poster is not None:
                visual_path = poster
            else:
                # Fallback: skip visual embedding for video without poster, still dedupe by sha256
                visual_path = None
        items.append(
            {
                "uid": f"prod:{r['id']}",
                "source": "prod",
                "db_id": r["id"],
                "label": label,
                "review_label": r["review_label"] or "",
                "top_group": r["top_group"] or "",
                "status": r["status"] or "",
                "is_reviewed": bool((r["review_label"] or "").strip()),
                "media_type": "video" if is_video else "image",
                "media_path": str(media_path),
                "visual_path": str(visual_path) if visual_path else "",
                "sha256": (r["sha256"] or "").strip() or sha256_file(media_path),
                "score": r["score"],
                "sender_id": r["sender_id"] or "",
                "sender_name": r["sender_name"] or "",
                "group_name": r["group_name"] or "",
                "created_at": r["created_at"] or "",
                "file_size": media_path.stat().st_size,
            }
        )
    print(f"[load] prod items: {len(items)} (missing files skipped: {missing})")
    return items


def load_local_raw_items(local_raw_dir: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not local_raw_dir.is_dir():
        return items
    for label in VALID_LABELS:
        cls_dir = local_raw_dir / label
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.rglob("*")):
            if not p.is_file() or p.name.startswith("."):
                continue
            ext = p.suffix.lower()
            if ext not in IMAGE_EXTS and ext not in VIDEO_EXTS:
                continue
            is_video = ext in VIDEO_EXTS
            digest = sha256_file(p)
            rel = p.relative_to(local_raw_dir).as_posix()
            items.append(
                {
                    "uid": f"local:{rel}",
                    "source": "local_raw",
                    "db_id": rel,
                    "label": label,
                    "review_label": label,
                    "top_group": "",
                    "status": "local_raw",
                    "is_reviewed": True,
                    "media_type": "video" if is_video else "image",
                    "media_path": str(p),
                    "visual_path": "" if is_video else str(p),
                    "sha256": digest,
                    "score": None,
                    "sender_id": "",
                    "sender_name": "local_raw",
                    "group_name": label,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)),
                    "file_size": p.stat().st_size,
                }
            )
    print(f"[load] local_raw items: {len(items)}")
    return items


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def extract_visual_features(
    items: list[dict[str, Any]],
    backbone_name: str = "vit_small_patch14_dinov2.lvd142m",
    batch_size: int = 128,
    device_str: str = "cuda",
) -> tuple[list[int | None], np.ndarray | None, list[int]]:
    """Return per-item dhash, L2-normalized embeddings for valid visual items, and their item indices."""
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"[embed] Loading {backbone_name} on {device}...", flush=True)
    model = timm.create_model(backbone_name, pretrained=True, num_classes=0, img_size=224)
    model.eval().to(device)

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

    dhashes: list[int | None] = [None] * len(items)
    valid_indices: list[int] = []
    batch_tensors: list[np.ndarray] = []
    batch_idx: list[int] = []
    emb_chunks: list[np.ndarray] = []

    t0 = time.time()
    bad_images = 0

    def flush_batch() -> None:
        if not batch_tensors:
            return
        x = torch.from_numpy(np.stack(batch_tensors, axis=0)).to(device, non_blocking=True)
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            feats = model(x)
            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=-1)
        emb_chunks.append(feats.cpu().numpy())
        valid_indices.extend(batch_idx)
        batch_tensors.clear()
        batch_idx.clear()

    for i, item in enumerate(items):
        vpath = item.get("visual_path")
        if not vpath:
            item["width"] = 0
            item["height"] = 0
            continue
        try:
            with Image.open(vpath) as raw_im:
                im = pick_gif_nonblank_frame(raw_im) if Path(vpath).suffix.lower() == ".gif" else raw_im
                im.load()
                w, h = im.size
                item["width"] = w
                item["height"] = h
                dhashes[i] = compute_dhash(im)
                lb = letterbox_rgb(im, 224)
                arr = np.asarray(lb, dtype=np.float32).transpose(2, 0, 1) / 255.0
                arr = (arr - mean) / std
                batch_tensors.append(arr)
                batch_idx.append(i)
        except Exception:
            bad_images += 1
            item["width"] = 0
            item["height"] = 0
            continue

        if len(batch_tensors) >= batch_size:
            flush_batch()
            if len(valid_indices) % 1024 < batch_size:
                print(
                    f"    Embedded {len(valid_indices)}/{len(items)} images in {time.time()-t0:.1f}s...",
                    flush=True,
                )

    flush_batch()
    embeddings = np.concatenate(emb_chunks, axis=0) if emb_chunks else None
    print(
        f"[embed] Done: {len(valid_indices)} visual items embedded in {time.time()-t0:.1f}s (unreadable: {bad_images})",
        flush=True,
    )
    return dhashes, embeddings, valid_indices


def run_clustering(
    items: list[dict[str, Any]],
    dhashes: list[int | None],
    embeddings: np.ndarray | None,
    valid_indices: list[int],
    dhash_threshold: int = 5,
    cos_threshold: float = 0.94,
    device_str: str = "cuda",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    n = len(items)
    uf = UnionFind(n)
    edge_reasons: dict[tuple[int, int], str] = {}
    edge_scores: dict[tuple[int, int], float] = {}

    def link(a: int, b: int, reason: str, score: float) -> None:
        if a == b:
            return
        if a > b:
            a, b = b, a
        uf.union(a, b)
        prev = edge_scores.get((a, b), -1.0)
        if score > prev:
            edge_scores[(a, b)] = score
            edge_reasons[(a, b)] = reason

    # 1. Exact SHA-256
    sha_map: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(items):
        if it["sha256"]:
            sha_map[it["sha256"]].append(i)
    sha_links = 0
    for idxs in sha_map.values():
        if len(idxs) > 1:
            base = idxs[0]
            for other in idxs[1:]:
                link(base, other, "sha256", 1.0)
                sha_links += 1

    # 2. Perceptual dHash (exact / near)
    dhash_links = 0
    valid_dh = [(i, dh) for i, dh in enumerate(dhashes) if dh is not None]
    # Fast check via numpy bitpopcount or bucketed compare
    if valid_dh:
        dh_indices = [x[0] for x in valid_dh]
        dh_vals = np.array([x[1] for x in valid_dh], dtype=np.uint64)
        # Split into 4 16-bit chunks: pigeonhole principle for hamming <= 5 means at least one 16-bit chunk differs by <=1,
        # actually for N~7000, vectorized XOR in chunks of 512 is < 0.3s in numpy!
        pop_lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
        m = len(dh_vals)
        for start in range(0, m, 256):
            end = min(m, start + 256)
            xor = dh_vals[start:end, None] ^ dh_vals[None, :]
            # popcount 64-bit via 8 bytes
            dist = np.zeros(xor.shape, dtype=np.uint8)
            for shift in range(0, 64, 8):
                dist += pop_lut[(xor >> np.uint64(shift)) & np.uint64(0xFF)]
            rows_idx, cols_idx = np.where(dist <= dhash_threshold)
            for r_i, c_i in zip(rows_idx.tolist(), cols_idx.tolist()):
                gi = start + r_i
                if c_i <= gi:
                    continue
                a, b = dh_indices[gi], dh_indices[c_i]
                d = int(dist[r_i, c_i])
                link(a, b, f"dhash={d}", 0.999 - d * 0.005)
                dhash_links += 1

    # 3. DINOv2 Cosine Similarity on GPU
    cos_links = 0
    if embeddings is not None and len(valid_indices) > 1:
        device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
        E = torch.from_numpy(embeddings).to(device)
        m = E.shape[0]
        chunk = 1024
        for start in range(0, m, chunk):
            end = min(m, start + chunk)
            sim = E[start:end] @ E.T  # (B, m)
            mask = sim >= cos_threshold
            r_idx, c_idx = torch.where(mask)
            vals = sim[r_idx, c_idx].cpu().tolist()
            for r_i, c_i, val in zip(r_idx.cpu().tolist(), c_idx.cpu().tolist(), vals):
                gi = start + r_i
                if c_i <= gi:
                    continue
                a, b = valid_indices[gi], valid_indices[c_i]
                link(a, b, f"cos={val:.3f}", float(val))
                cos_links += 1

    print(f"[cluster] Links found: sha256={sha_links}, dhash={dhash_links}, cosine>={cos_threshold}: {cos_links}")

    # Group connected components
    comp: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comp[uf.find(i)].append(i)

    def item_priority(it: dict[str, Any]) -> tuple:
        return (
            1 if it["source"] == "prod" else 0,
            1 if it["is_reviewed"] else 0,
            it.get("width", 0) * it.get("height", 0),
            it.get("file_size", 0),
            it.get("created_at", ""),
        )

    clusters: list[dict[str, Any]] = []
    stats = Counter()
    conflict_pairs = Counter()

    for cid, idxs in enumerate(sorted(comp.values(), key=lambda g: (-len(g), g[0]))):
        members = [items[i] for i in idxs]
        members_sorted = sorted(members, key=item_priority, reverse=True)
        labels = sorted({m["label"] for m in members})
        is_conflict = len(labels) > 1

        # Collect match reasons inside this cluster
        reasons: list[str] = []
        max_sim = 0.0
        min_sim = 1.0
        idx_set = set(idxs)
        for i in idxs:
            for j in idxs:
                if i < j and (i, j) in edge_reasons:
                    reasons.append(edge_reasons[(i, j)])
                    sc = edge_scores[(i, j)]
                    max_sim = max(max_sim, sc)
                    min_sim = min(min_sim, sc)
        if not reasons:
            min_sim = 1.0

        if len(members) == 1:
            ctype = "unique"
            stats["unique"] += 1
        elif is_conflict:
            ctype = "conflict"
            stats["conflict_clusters"] += 1
            stats["conflict_items"] += len(members)
            conflict_pairs[" vs ".join(labels)] += 1
        else:
            ctype = "same_label_dup"
            stats["same_label_dup_clusters"] += 1
            stats["same_label_dup_removed"] += len(members) - 1

        clusters.append(
            {
                "cluster_id": f"c{cid:05d}",
                "type": ctype,
                "labels": labels,
                "size": len(members),
                "max_sim": round(max_sim, 4) if len(members) > 1 else 1.0,
                "min_sim": round(min_sim, 4) if len(members) > 1 else 1.0,
                "reasons": sorted(set(reasons))[:8],
                "recommended_uid": members_sorted[0]["uid"],
                "recommended_label": members_sorted[0]["label"] if not is_conflict else "",
                "members": members_sorted,
            }
        )

    summary = {
        "total_input_items": n,
        "total_clusters": len(clusters),
        "unique_items": stats["unique"],
        "same_label_dup_clusters": stats["same_label_dup_clusters"],
        "same_label_dup_removed": stats["same_label_dup_removed"],
        "conflict_clusters": stats["conflict_clusters"],
        "conflict_items": stats["conflict_items"],
        "conflict_breakdown": dict(conflict_pairs),
        "dhash_threshold": dhash_threshold,
        "cos_threshold": cos_threshold,
    }
    return clusters, summary


def export_clean_dataset(work_dir: Path, clean_dir: Path) -> dict[str, Any]:
    clusters = json.loads((work_dir / "clusters.json").read_text(encoding="utf-8"))
    res_path = work_dir / "resolutions.json"
    resolutions: dict[str, Any] = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}

    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    for lbl in VALID_LABELS:
        (clean_dir / lbl).mkdir(parents=True, exist_ok=True)

    counts = Counter()
    unresolved = 0
    manifest_rows: list[dict[str, Any]] = []

    def place_file(item: dict[str, Any], target_label: str) -> None:
        src = Path(item["media_path"])
        if not src.is_file():
            return
        ext = src.suffix.lower() or ".jpg"
        short_hash = (item.get("sha256") or hashlib.sha256(str(src).encode()).hexdigest())[:16]
        dst = clean_dir / target_label / f"{short_hash}{ext}"
        idx = 1
        while dst.exists():
            dst = clean_dir / target_label / f"{short_hash}_{idx}{ext}"
            idx += 1
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        counts[target_label] += 1
        manifest_rows.append(
            {
                "path": str(dst.relative_to(clean_dir).as_posix()),
                "label": target_label,
                "source": item["source"],
                "uid": item["uid"],
                "media_type": item["media_type"],
                "sha256": item["sha256"],
                "review_label": item["review_label"],
                "top_group": item["top_group"],
                "score": item["score"],
            }
        )

    for c in clusters:
        ctype = c["type"]
        if ctype in ("unique", "same_label_dup"):
            rep = c["members"][0]
            place_file(rep, rep["label"])
        elif ctype == "conflict":
            res = resolutions.get(c["cluster_id"])
            if not res:
                unresolved += 1
                continue
            action = res.get("action")
            if action in VALID_LABELS:
                rep_uid = res.get("keep_uid")
                rep = next((m for m in c["members"] if m["uid"] == rep_uid), c["members"][0])
                place_file(rep, action)
            elif action == "keep_separate":
                overrides = res.get("per_item", {})
                for m in c["members"]:
                    lbl = overrides.get(m["uid"], m["label"])
                    if lbl in VALID_LABELS:
                        place_file(m, lbl)
            elif action == "drop":
                continue

    with (clean_dir / "manifest.jsonl").open("w", encoding="utf-8") as f:
        for row in manifest_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "counts": dict(counts),
        "total_exported": sum(counts.values()),
        "unresolved_conflicts": unresolved,
        "clean_dir": str(clean_dir),
    }
    (clean_dir / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Visual deduplication & conflict detection for dataset")
    parser.add_argument("--prod-dir", type=Path, default=PROD_DIR)
    parser.add_argument("--local-raw-dir", type=Path, default=LOCAL_RAW_DIR)
    parser.add_argument("--no-local-raw", action="store_true", help="Only use prod dataset, exclude local dataset_raw")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    parser.add_argument("--dhash-threshold", type=int, default=5)
    parser.add_argument("--cos-threshold", type=float, default=0.94)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--export-only", action="store_true", help="Apply resolutions.json and export dataset_clean")
    args = parser.parse_args()

    if args.export_only:
        report = export_clean_dataset(args.work_dir, args.clean_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    args.work_dir.mkdir(parents=True, exist_ok=True)
    items = load_prod_items(args.prod_dir)
    if not args.no_local_raw:
        items.extend(load_local_raw_items(args.local_raw_dir))

    dhashes, embeddings, valid_indices = extract_visual_features(items, batch_size=args.batch_size)
    clusters, summary = run_clustering(
        items,
        dhashes,
        embeddings,
        valid_indices,
        dhash_threshold=args.dhash_threshold,
        cos_threshold=args.cos_threshold,
    )

    (args.work_dir / "clusters.json").write_text(json.dumps(clusters, ensure_ascii=False), encoding="utf-8")
    (args.work_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== DEDUPE SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
