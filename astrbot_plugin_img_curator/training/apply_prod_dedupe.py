"""Build & apply safe, reversible V2 migration + visual deduplication on production SQLite.

Stdlib + Pillow + numpy only (no torch) so it can run directly on the Ubuntu server.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_SIGN_BIT = 1 << 63
_U64_MASK = (1 << 64) - 1


def _to_signed64(val: int) -> int:
    val &= _U64_MASK
    return val - (1 << 64) if val >= _SIGN_BIT else val


def compute_dhash(path: Path, hash_size: int = 8) -> int | None:
    try:
        with Image.open(path) as img:
            n_frames = getattr(img, "n_frames", 1)
            if n_frames > 1:
                try:
                    img.seek(n_frames // 2)
                except EOFError:
                    img.seek(0)
            work = ImageOps.exif_transpose(img).convert("L").resize(
                (hash_size + 1, hash_size), getattr(Image, "Resampling", Image).LANCZOS
            )
            arr = np.asarray(work, dtype=np.int16)
            diff = arr[:, 1:] > arr[:, :-1]
            bits = 0
            for val in diff.flatten():
                bits = (bits << 1) | int(bool(val))
            return _to_signed64(bits)
    except Exception:
        return None


def build_plan(work_dir: Path, out_plan: Path) -> dict[str, Any]:
    clusters = json.loads((work_dir / "clusters.json").read_text(encoding="utf-8"))
    res_path = work_dir / "resolutions.json"
    resolutions = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}

    actions: list[dict[str, Any]] = []
    stats = Counter()

    for c in clusters:
        prod_members = [m for m in c["members"] if m["source"] == "prod"]
        if len(prod_members) <= 1:
            # Check if single prod member was in a conflict with local_raw and user overrode label
            if len(prod_members) == 1 and c["type"] == "conflict":
                res = resolutions.get(c["cluster_id"])
                if res and res.get("action") in ("collect", "skip", "suspicious"):
                    m = prod_members[0]
                    if res["action"] != m["label"]:
                        actions.append(
                            {
                                "cluster_id": c["cluster_id"],
                                "kind": "relabel_only",
                                "keep_id": m["db_id"],
                                "target_label": res["action"],
                                "drop_ids": [],
                            }
                        )
                        stats["relabel_only"] += 1
            continue

        # Safety: skip GIF clusters that were NOT exact sha256 matches
        has_gif = any(str(m.get("media_path", "")).lower().endswith(".gif") for m in prod_members)
        reasons = c.get("reasons") or []
        only_sha = bool(reasons) and all(r == "sha256" for r in reasons)
        if has_gif and not only_sha:
            stats["skipped_gif_visual_cluster"] += 1
            continue

        if c["type"] == "same_label_dup":
            keep = prod_members[0]
            drops = prod_members[1:]
            actions.append(
                {
                    "cluster_id": c["cluster_id"],
                    "kind": "merge_same_label",
                    "keep_id": keep["db_id"],
                    "target_label": keep["label"],
                    "drop_ids": [m["db_id"] for m in drops],
                }
            )
            stats["merge_same_label_groups"] += 1
            stats["total_drops"] += len(drops)
        elif c["type"] == "conflict":
            res = resolutions.get(c["cluster_id"])
            if not res:
                stats["unresolved_conflict"] += 1
                continue
            act = res.get("action")
            if act == "keep_separate":
                stats["kept_separate"] += 1
                continue
            if act == "drop":
                actions.append(
                    {
                        "cluster_id": c["cluster_id"],
                        "kind": "drop_all",
                        "keep_id": "",
                        "target_label": "",
                        "drop_ids": [m["db_id"] for m in prod_members],
                    }
                )
                stats["drop_all_groups"] += 1
                stats["total_drops"] += len(prod_members)
            elif act in ("collect", "skip", "suspicious"):
                keep = prod_members[0]
                drops = prod_members[1:]
                actions.append(
                    {
                        "cluster_id": c["cluster_id"],
                        "kind": "merge_conflict",
                        "keep_id": keep["db_id"],
                        "target_label": act,
                        "drop_ids": [m["db_id"] for m in drops],
                    }
                )
                stats["merge_conflict_groups"] += 1
                stats["total_drops"] += len(drops)

    payload = {"generated_at": datetime.now().isoformat(timespec="seconds"), "stats": dict(stats), "actions": actions}
    out_plan.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _ensure_v2_schema(con: sqlite3.Connection) -> None:
    cols = {r[1] for r in con.execute("PRAGMA table_info(images)")}
    for col, typ in [
        ("dhash", "INTEGER"),
        ("decision", "TEXT"),
        ("decision_detail", "TEXT"),
        ("model_version", "TEXT"),
        ("distinct_senders", "INTEGER NOT NULL DEFAULT 1"),
        ("distinct_groups", "INTEGER NOT NULL DEFAULT 1"),
        ("is_repost", "INTEGER NOT NULL DEFAULT 0"),
        ("exported_batch_id", "TEXT"),
        ("exported_at", "TEXT"),
    ]:
        if col not in cols:
            con.execute(f"ALTER TABLE images ADD COLUMN {col} {typ}")
    con.execute("CREATE INDEX IF NOT EXISTS idx_images_dhash ON images(dhash)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_images_repost ON images(is_repost)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_images_exported ON images(exported_batch_id)")

    seen_cols = {r[1] for r in con.execute("PRAGMA table_info(seen)")}
    if "dhash" not in seen_cols:
        con.execute("ALTER TABLE seen ADD COLUMN dhash INTEGER")
    con.execute("CREATE INDEX IF NOT EXISTS idx_seen_dhash ON seen(dhash)")

    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS image_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            dhash INTEGER,
            sender_id TEXT NOT NULL DEFAULT '',
            sender_name TEXT DEFAULT '',
            group_id TEXT NOT NULL DEFAULT '',
            group_name TEXT DEFAULT '',
            message_id TEXT DEFAULT '',
            burst_id TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_events_image ON image_events(image_id);
        CREATE INDEX IF NOT EXISTS idx_events_sender ON image_events(sender_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_events_burst ON image_events(burst_id);
        CREATE TABLE IF NOT EXISTS export_batches (
            batch_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            mode TEXT NOT NULL,
            labels TEXT NOT NULL,
            only_reviewed INTEGER NOT NULL DEFAULT 1,
            counts_json TEXT NOT NULL,
            total_files INTEGER NOT NULL DEFAULT 0,
            note TEXT DEFAULT ''
        );
        """
    )
    ev_n = con.execute("SELECT COUNT(*) FROM image_events").fetchone()[0]
    if ev_n == 0:
        con.execute(
            """
            INSERT INTO image_events
                (image_id, sha256, dhash, sender_id, sender_name, group_id, group_name, message_id, burst_id, created_at)
            SELECT id, sha256, dhash, COALESCE(sender_id,''), COALESCE(sender_name,''),
                   COALESCE(group_id,''), COALESCE(group_name,''), COALESCE(message_id,''), '', created_at
            FROM images
            """
        )


def apply_plan(
    *,
    data_dir: Path,
    plan_path: Path,
    apply: bool = False,
    backfill_dhash: bool = True,
) -> dict[str, Any]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    db_path = data_dir / "state.sqlite3"
    if not db_path.is_file():
        raise FileNotFoundError(db_path)

    if apply:
        bak = data_dir / f"state.sqlite3.bak-v2dedupe-{time.strftime('%Y%m%d-%H%M%S')}"
        src_con = sqlite3.connect(str(db_path))
        dst_con = sqlite3.connect(str(bak))
        src_con.backup(dst_con)
        dst_con.close()
        src_con.close()
        print(f"[backup] Saved consistent DB backup to {bak}")

    con = sqlite3.connect(str(db_path) if apply else f"file:{db_path}?mode=ro", uri=not apply)
    con.row_factory = sqlite3.Row
    if apply:
        _ensure_v2_schema(con)

    trash_dir = data_dir / "_dedupe_trash"
    if apply:
        trash_dir.mkdir(parents=True, exist_ok=True)

    summary = Counter()
    repost_detected = 0

    def move_to_trash(path_str: str | None) -> bool:
        if not path_str:
            return False
        p = Path(path_str)
        if not p.is_file():
            return False
        if not apply:
            return True
        dst = trash_dir / p.name
        i = 1
        while dst.exists():
            dst = trash_dir / f"{p.stem}_{i}{p.suffix}"
            i += 1
        shutil.move(str(p), str(dst))
        return True

    for act in plan["actions"]:
        kind = act["kind"]
        keep_id = act.get("keep_id") or ""
        target_label = act.get("target_label") or ""
        drop_ids = act.get("drop_ids") or []

        keep_row = con.execute("SELECT * FROM images WHERE id=?", (keep_id,)).fetchone() if keep_id else None
        if keep_id and keep_row is None:
            summary["keep_missing"] += 1
            continue

        # Merge drop rows into keep_id
        for did in drop_ids:
            drow = con.execute("SELECT * FROM images WHERE id=?", (did,)).fetchone()
            if drow is None:
                continue
            summary["rows_dropped"] += 1
            if move_to_trash(drow["stored_path"]):
                summary["files_trashed"] += 1
            if move_to_trash(drow["poster_path"]):
                summary["posters_trashed"] += 1
            if apply:
                if keep_id:
                    # Preserve sender/group appearance event under keep_id
                    con.execute(
                        """
                        INSERT INTO image_events
                            (image_id, sha256, dhash, sender_id, sender_name, group_id, group_name, message_id, burst_id, created_at)
                        VALUES (?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            keep_id, drow["sha256"], drow["dhash"] if "dhash" in drow.keys() else None,
                            drow["sender_id"] or "", drow["sender_name"] or "",
                            drow["group_id"] or "", drow["group_name"] or "",
                            drow["message_id"] or "", "", drow["created_at"],
                        ),
                    )
                    # Keep dropped sha256 in seen pointing to canonical keep_id so it never re-enters!
                    con.execute(
                        "INSERT OR REPLACE INTO seen(sha256, image_id, status, score, margin, latency_ms, first_seen, last_seen, dhash) "
                        "VALUES(?,?,?,?,?,?,?,?,?)",
                        (
                            drow["sha256"], keep_id, keep_row["status"], drow["score"], drow["margin"],
                            drow["latency_ms"], drow["created_at"], drow["created_at"],
                            drow["dhash"] if "dhash" in drow.keys() else None,
                        ),
                    )
                con.execute("DELETE FROM images WHERE id=?", (did,))

        # Update keep_row label / repost stats if needed
        if keep_id and keep_row is not None and apply:
            if kind in ("merge_conflict", "relabel_only") and target_label in ("collect", "skip", "suspicious"):
                new_status = "saved" if target_label == "collect" else ("rejected" if target_label == "skip" else keep_row["status"])
                con.execute(
                    "UPDATE images SET review_label=?, status=?, reviewed_at=? WHERE id=?",
                    (target_label, new_status, datetime.now().astimezone().isoformat(timespec="seconds"), keep_id),
                )
                con.execute("UPDATE seen SET status=? WHERE image_id=?", (new_status, keep_id))
                summary["relabeled"] += 1

            st = con.execute(
                """
                SELECT
                    COUNT(DISTINCT CASE WHEN sender_id NOT IN ('', '1094950020') THEN sender_id END) AS ns,
                    COUNT(DISTINCT CASE WHEN group_id <> '' THEN group_id END) AS ng
                FROM image_events WHERE image_id=?
                """,
                (keep_id,),
            ).fetchone()
            ns = max(1, int(st["ns"] or 0))
            ng = max(1, int(st["ng"] or 0))
            is_rep = 1 if (int(st["ns"] or 0) >= 2 and int(st["ng"] or 0) >= 2) else 0
            if is_rep:
                repost_detected += 1
            con.execute(
                "UPDATE images SET distinct_senders=?, distinct_groups=?, is_repost=? WHERE id=?",
                (ns, ng, is_rep, keep_id),
            )

    # Backfill dhash on all remaining images
    if apply and backfill_dhash:
        rows = con.execute("SELECT id, sha256, stored_path, poster_path, source_type FROM images WHERE dhash IS NULL").fetchall()
        dh_done = 0
        for r in rows:
            p = Path(r["poster_path"]) if (r["source_type"] == "video" and r["poster_path"]) else Path(r["stored_path"] or "")
            if not p.is_file():
                continue
            dh = compute_dhash(p)
            if dh is not None:
                con.execute("UPDATE images SET dhash=? WHERE id=?", (dh, r["id"]))
                con.execute("UPDATE seen SET dhash=? WHERE image_id=?", (dh, r["id"]))
                dh_done += 1
        summary["dhash_backfilled"] = dh_done

    if apply:
        con.commit()
    con.close()
    result = {"apply": apply, "summary": dict(summary), "repost_detected": repost_detected}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or apply production deduplication + V2 migration")
    parser.add_argument("--build-plan", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path(__file__).resolve().parent / "dedupe_work")
    parser.add_argument("--plan", type=Path, default=Path(__file__).resolve().parent / "dedupe_work" / "prod_dedupe_plan.json")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--apply", action="store_true", help="Actually modify DB and move duplicate files to _dedupe_trash")
    parser.add_argument("--no-dhash", action="store_true")
    args = parser.parse_args()

    if args.build_plan:
        payload = build_plan(args.work_dir, args.plan)
        print(json.dumps(payload["stats"], ensure_ascii=False, indent=2))
        return
    if args.data_dir is None:
        parser.error("--data-dir is required unless --build-plan is set")
    apply_plan(data_dir=args.data_dir, plan_path=args.plan, apply=args.apply, backfill_dhash=not args.no_dhash)


if __name__ == "__main__":
    main()
