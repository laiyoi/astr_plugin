"""Bounded image/video queue with the DINOv2 three-class decision layer."""

from __future__ import annotations

import asyncio
import json
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image

from .config import PluginConfig
from .decision import DecisionOutcome, apply_watermark_override, evaluate_decision
from .model import ModelUnavailable, TasteOnnxModel, TasteResult
from .phash import compute_dhash
from .sources import ImageFetchError, ImageFetcher, sanitize_image
from .store import Store
from .video import FrameExtractionError, extract_frames
from .watermark import CornerWatermarkDetector


@dataclass
class Job:
    image: object
    sender_id: str = ""
    sender_name: str = ""
    group_id: str = ""
    group_name: str = ""
    message_id: str = ""
    media_type: str = "image"
    burst_id: str = ""
    enqueued_at: str = field(
        default_factory=lambda: datetime.now().astimezone().isoformat(timespec="seconds")
    )


class CuratorPipeline:
    def __init__(self, cfg: PluginConfig, store: Store, model: TasteOnnxModel, logger):
        self.cfg = cfg
        self.store = store
        self.model = model
        self.logger = logger
        self.paused = store.get_paused()
        self.on_saved = None
        self._queue: asyncio.Queue[Job | None] | None = None
        self._worker: asyncio.Task | None = None
        self._stopping = False
        self._jobs_processed = 0
        self._fetcher = ImageFetcher(
            max_bytes=cfg.max_file_bytes,
            max_pixels=cfg.max_image_pixels,
            min_side=cfg.min_image_side,
            timeout_sec=cfg.image_download_timeout_sec,
        )
        self._watermark = CornerWatermarkDetector()

    async def start(self) -> None:
        if self._queue is not None:
            return
        self.cfg.ensure_directories()
        self._queue = asyncio.Queue(maxsize=self.cfg.queue_size)
        await self._fetcher.start()
        self._worker = asyncio.create_task(self._run(), name="img-curator-worker")
        self.logger.info("图片筛选队列已启动 (容量 %d, 目录 %s)", self.cfg.queue_size, self.cfg.save_dir)

    async def stop(self) -> None:
        self._stopping = True
        if self._worker:
            self._worker.cancel()
            try:
                await self._worker
            except asyncio.CancelledError:
                pass
            self._worker = None
        await self._fetcher.close()
        self._queue = None

    def queue_size(self) -> int:
        return self._queue.qsize() if self._queue is not None else 0

    async def enqueue(self, job: Job) -> bool:
        if self._stopping or self._queue is None:
            return False
        if self.paused or not self.cfg.enabled:
            return False
        try:
            self._queue.put_nowait(job)
            return True
        except asyncio.QueueFull:
            self.store.incr_meta("queue_dropped")
            self.logger.warning("队列已满 (%d)，丢弃群 %s 的一张媒体", self.cfg.queue_size, job.group_id)
            return False

    async def _run(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            try:
                if job is not None:
                    await self._process(job)
                    self._jobs_processed += 1
                    if self._jobs_processed % 20 == 0:
                        await asyncio.to_thread(self.sweep_expired_pending)
            except asyncio.CancelledError:
                raise
            except Exception:
                self.store.incr_meta("errors")
                self.logger.exception("处理媒体时发生未预期错误")
            finally:
                self._queue.task_done()

    def _model_threshold(self) -> float:
        clf = getattr(self.model, "_classifier", None)
        if clf is not None and hasattr(clf, "threshold"):
            return float(clf.threshold)
        return 0.5

    def _model_version(self) -> str:
        clf = getattr(self.model, "_classifier", None)
        if clf is not None and hasattr(clf, "version"):
            return str(clf.version)
        return str(getattr(self.model, "key", ""))

    def _record_duplicate_event(
        self,
        existing: dict[str, Any],
        *,
        job: Job,
        sha256: str,
        dhash: int | None,
    ) -> None:
        image_id = str(existing.get("image_id") or "")
        if not image_id:
            return
        self.store.mark_seen(
            sha256,
            status=str(existing.get("status") or "saved"),
            image_id=image_id,
            dhash=dhash,
        )
        repost_info = self.store.record_event(
            image_id=image_id,
            sha256=sha256,
            dhash=dhash,
            sender_id=job.sender_id,
            sender_name=job.sender_name,
            group_id=job.group_id,
            group_name=job.group_name,
            message_id=job.message_id,
            burst_id=job.burst_id,
            repost_min_groups=self.cfg.repost_min_groups,
            repost_min_senders=self.cfg.repost_min_senders,
        )
        if repost_info["is_repost"]:
            self.logger.info(
                "检测到跨群跨人重复图（疑似网图）: image=%s senders=%d groups=%d",
                image_id,
                repost_info["distinct_senders"],
                repost_info["distinct_groups"],
            )
            if self.cfg.repost_auto_downgrade:
                row = self.store.get_image(image_id)
                if row and row.get("status") == "saved" and not (row.get("review_label") or "").strip():
                    self._move_row_status(row, new_status="pending", decision="repost_flagged")

    async def _process(self, job: Job) -> None:
        if self.paused or not self.cfg.enabled:
            return
        if job.media_type == "video":
            await self._process_video(job)
            return

        temp = None
        try:
            temp = await self._fetcher.fetch(job.image, self.cfg.tmp_dir)
            dhash = await asyncio.to_thread(compute_dhash, temp.path)
            if self.cfg.dedupe:
                existing = self.store.find_by_sha(temp.sha256)
                if existing is None and self.cfg.dhash_dedupe and dhash is not None:
                    existing = self.store.find_by_dhash(dhash, max_dist=self.cfg.dhash_threshold)
                if existing is not None:
                    self._record_duplicate_event(existing, job=job, sha256=temp.sha256, dhash=dhash)
                    if self.store.refresh_sender_metadata(
                        str(existing.get("sha256") or temp.sha256),
                        sender_id=job.sender_id,
                        sender_name=job.sender_name,
                        group_id=job.group_id,
                        group_name=job.group_name,
                        message_id=job.message_id,
                    ):
                        self.logger.info(
                            "重复图片已补全发送者元数据: %s -> %s",
                            existing.get("image_id"), job.sender_id,
                        )
                    row = self.store.get_image(str(existing.get("image_id") or ""))
                    if row and not row.get("review_label") and str(row.get("top_group") or "") in {"", "unlabeled"}:
                        result = await self._classify_or_error(temp.path, "重复图片")
                        if result is not None:
                            self.store.update_prediction(
                                row["id"], label=result.label, score=result.score,
                                margin=self._margin(result), latency_ms=result.inference_ms,
                                model=self.model.key,
                            )
                            self.logger.info(
                                "重复图片已补全模型预测: %s -> %s", row["id"], result.label
                            )
                    self.store.incr_meta("duplicates")
                    return
            result = await self._classify_or_error(temp.path, "图片")
            if result is None:
                return
            with Image.open(temp.path) as image:
                width, height = image.size
            await self._finalize(
                job,
                result=result,
                source_path=temp.path,
                sha256=temp.sha256,
                dhash=dhash,
                ext=temp.ext,
                mime=temp.mime,
                width=width,
                height=height,
                source=temp.source,
                source_type="image",
                frame_time=None,
            )
        except ImageFetchError as exc:
            self.store.incr_meta("errors")
            self.logger.warning("图片获取失败，未保存: %s", exc)
        finally:
            if temp is not None:
                temp.cleanup()

    async def _process_video(self, job: Job) -> None:
        temp = None
        frames_dir = self.cfg.tmp_dir / f"frames_{uuid.uuid4().hex}"
        try:
            temp = await self._fetcher.fetch_video(
                job.image, self.cfg.tmp_dir, max_bytes=self.cfg.max_video_bytes
            )
            if self.cfg.dedupe:
                existing = self.store.find_by_sha(temp.sha256)
                if existing is not None:
                    if self.store.refresh_sender_metadata(
                        temp.sha256,
                        sender_id=job.sender_id,
                        sender_name=job.sender_name,
                        group_id=job.group_id,
                        group_name=job.group_name,
                        message_id=job.message_id,
                    ):
                        self.logger.info(
                            "重复视频已补全发送者元数据: %s -> %s",
                            existing.get("image_id"), job.sender_id,
                        )
                    self.store.incr_meta("duplicates")
                    return
            frames = await asyncio.to_thread(
                extract_frames,
                temp.path,
                frames_dir,
                max_frames=self.cfg.video_max_frames,
                max_seconds=self.cfg.video_max_seconds,
                fps=self.cfg.video_fps,
                timeout_sec=self.cfg.video_extract_timeout_sec,
            )
            best: tuple[TasteResult, Any] | None = None
            for frame in frames:
                result = await self._classify_or_error(frame.path, "视频帧")
                if result is None:
                    continue
                rank = result.class_scores.get("collect", 0.0) + result.class_scores.get("suspicious", 0.0)
                if best is None or rank > (
                    best[0].class_scores.get("collect", 0.0)
                    + best[0].class_scores.get("suspicious", 0.0)
                ):
                    best = (result, frame)
            if best is None:
                self.store.incr_meta("errors")
                self.logger.warning("视频没有可识别的帧，未保存: %s", temp.sha256[:12])
                return
            result, frame = best
            with Image.open(frame.path) as image:
                width, height = image.size
            await self._finalize_video(
                job,
                result=result,
                temp=temp,
                frame=frame,
                width=width,
                height=height,
            )
        except ImageFetchError as exc:
            self.store.incr_meta("errors")
            self.logger.warning("视频获取失败，未保存: %s", exc)
        except FrameExtractionError as exc:
            self.store.incr_meta("errors")
            self.logger.warning("视频抽帧失败，未保存: %s", exc)
        finally:
            if temp is not None:
                temp.cleanup()
            shutil.rmtree(frames_dir, ignore_errors=True)

    async def _finalize_video(
        self,
        job: Job,
        *,
        result: TasteResult,
        temp,
        frame,
        width: int,
        height: int,
    ) -> None:
        outcome = self._decision_outcome(job, result)
        status = outcome.status
        dhash = await asyncio.to_thread(compute_dhash, frame.path)
        if status == "rejected":
            self.store.mark_seen(
                temp.sha256, status="rejected", score=result.score,
                margin=self._margin(result), latency_ms=result.inference_ms, dhash=dhash,
            )
            self.logger.info(
                "不收藏视频 sha=%s label=%s score=%.3f decision=%s",
                temp.sha256[:12], result.label, result.score, outcome.decision,
            )
            return
        if status == "pending" and not self._ensure_pending_capacity():
            self.store.mark_seen(
                temp.sha256, status="rejected", score=result.score,
                margin=self._margin(result), latency_ms=result.inference_ms, dhash=dhash,
            )
            self.logger.warning("待确认目录已达上限，视频未保存")
            return

        target_dir = self.cfg.save_dir if status == "saved" else self.cfg.pending_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        image_id = str(uuid.uuid4())
        ext = temp.ext if temp.ext in {".mp4", ".mov", ".webm", ".mkv"} else ".mp4"
        target = target_dir / f"{image_id}{ext}"
        poster = target_dir / f"{image_id}.poster.jpg"
        try:
            await asyncio.to_thread(shutil.copy2, temp.path, target)
            try:
                await asyncio.to_thread(sanitize_image, frame.path, poster, ".jpg")
            except Exception:
                poster.unlink(missing_ok=True)
                poster = None
            size_bytes = target.stat().st_size
        except OSError:
            target.unlink(missing_ok=True)
            poster.unlink(missing_ok=True) if poster else None
            self.store.incr_meta("errors")
            self.logger.exception("写入视频文件失败")
            return
        if size_bytes > self.cfg.max_video_bytes:
            target.unlink(missing_ok=True)
            if poster:
                poster.unlink(missing_ok=True)
            self.store.incr_meta("errors")
            self.logger.warning("视频超过体积上限，未保存")
            return

        record = {
            "id": image_id,
            "sha256": temp.sha256,
            "status": status,
            "source_type": "video",
            "frame_time": round(frame.time_sec, 2),
            "file_name": target.name,
            "stored_path": str(target),
            "poster_path": str(poster) if poster else None,
            "source": f"video({temp.source})",
            "mime": temp.mime,
            "width": width,
            "height": height,
            "size_bytes": size_bytes,
            "sender_id": job.sender_id,
            "sender_name": job.sender_name,
            "group_id": job.group_id,
            "group_name": job.group_name,
            "message_id": job.message_id,
            "score": result.score,
            "margin": self._margin(result),
            "top_group": outcome.top_group,
            "top_prompt": "",
            "model": self.model.key,
            "model_version": self._model_version(),
            "dhash": dhash,
            "decision": outcome.decision,
            "decision_detail": json.dumps(outcome.detail, ensure_ascii=False),
            "latency_ms": result.inference_ms,
            "review_label": "",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if not self.store.record_image(record, burst_id=job.burst_id):
            target.unlink(missing_ok=True)
            if poster:
                poster.unlink(missing_ok=True)
            self.store.incr_meta("duplicates")
            return
        if status == "saved" and self.cfg.reeval_on_save:
            await asyncio.to_thread(self.reevaluate_sender_pending, job.sender_id)
        await asyncio.to_thread(self.store.export_csv)
        if status == "saved" and self.on_saved is not None:
            try:
                await self.on_saved(job, target, record)
            except Exception:
                # The video is already stored and recorded; forwarding is a
                # best-effort side effect and must not fail the collection.
                self.logger.exception("收藏视频已保存，但自动转发失败: %s", image_id)
        self.logger.info(
            "已%s视频 %s | label=%s | score=%.3f | %.0f ms",
            "收藏" if status == "saved" else "转入缓存",
            image_id, result.label, result.score, result.inference_ms,
        )

    async def _classify_or_error(self, path: Path, label: str) -> TasteResult | None:
        try:
            return await self.model.classify(path)
        except ModelUnavailable as exc:
            self.store.incr_meta("model_errors")
            self.store.incr_meta("errors")
            self.logger.error("模型不可用，%s未保存: %s", label, exc)
            return None
        except Exception:
            self.store.incr_meta("model_errors")
            self.store.incr_meta("errors")
            self.logger.exception("模型推理失败，%s未保存", label)
            return None

    def _decision_outcome(self, job: Job, result: TasteResult) -> DecisionOutcome:
        return evaluate_decision(
            result=result,
            threshold=self._model_threshold(),
            sender_id=job.sender_id,
            sender_saved_count=self.store.count_saved_by_sender(job.sender_id),
            cold_start_used=self.store.count_cold_start_by_sender(job.sender_id),
            burst_scores=self.store.recent_burst_scores(
                sender_id=job.sender_id,
                group_id=job.group_id,
                window_sec=self.cfg.burst_window_sec,
                burst_id=job.burst_id,
            ),
            cfg=self.cfg,
        )

    def _decision(self, job: Job, result: TasteResult) -> str:
        return self._decision_outcome(job, result).status

    def _move_row_status(self, row: dict[str, Any], *, new_status: str, decision: str) -> bool:
        """Move stored media/poster file and transition a pending row atomically."""
        src = Path(str(row.get("stored_path") or ""))
        poster_src = Path(str(row.get("poster_path") or "")) if row.get("poster_path") else None
        if new_status == "saved":
            dest_dir = self.cfg.save_dir
        elif new_status == "pending":
            dest_dir = self.cfg.pending_dir
        else:
            dest_dir = self.cfg.skip_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        new_path: str | None = None
        new_name: str | None = None
        new_poster: str | None = None
        if src.is_file():
            dst = dest_dir / src.name
            if dst != src:
                try:
                    shutil.move(str(src), str(dst))
                except OSError:
                    return False
            new_path = str(dst)
            new_name = dst.name
        if poster_src and poster_src.is_file():
            pdst = dest_dir / poster_src.name
            if pdst != poster_src:
                try:
                    shutil.move(str(poster_src), str(pdst))
                except OSError:
                    pass
            new_poster = str(pdst)
        if row.get("status") == "pending":
            return self.store.transition_pending(
                row["id"],
                new_status=new_status,
                decision=decision,
                file_name=new_name,
                stored_path=new_path,
                poster_path=new_poster,
            )
        # Non-pending downgrade (e.g. saved -> pending on repost flag)
        with self.store._lock:
            self.store._conn.execute(
                "UPDATE images SET status=?, decision=?, file_name=COALESCE(?,file_name), "
                "stored_path=COALESCE(?,stored_path), poster_path=COALESCE(?,poster_path) WHERE id=?",
                (new_status, decision, new_name, new_path, new_poster, row["id"]),
            )
            self.store._conn.execute("UPDATE seen SET status=? WHERE image_id=?", (new_status, row["id"]))
        return True

    def _ensure_pending_capacity(self) -> bool:
        if self.cfg.max_pending_files <= 0:
            return True
        if self.store.count_status("pending") < self.cfg.max_pending_files:
            return True
        if self.cfg.pending_evict == "reject_new":
            return False
        cand = self.store.evict_pending_candidate(self.cfg.pending_evict)
        if cand is None:
            return False
        return self._move_row_status(cand, new_status="rejected", decision="evicted")

    def reevaluate_sender_pending(self, sender_id: str) -> int:
        """Re-evaluate all pending items for a sender when their saved count changes."""
        pending = self.store.pending_by_sender(sender_id)
        if not pending:
            return 0
        count = self.store.count_saved_by_sender(sender_id)
        if count < self.cfg.suspicious_cache_below:
            return 0
        changed = 0
        target_status = "saved" if count >= self.cfg.suspicious_save_at else "rejected"
        target_decision = "history_save" if target_status == "saved" else "history_skip"
        for row in pending:
            if self._move_row_status(row, new_status=target_status, decision=target_decision):
                changed += 1
        if changed:
            self.logger.info(
                "触发待观察重评 sender=%s saved=%d -> %d 项转为 %s",
                sender_id, count, changed, target_status,
            )
        return changed

    def sweep_expired_pending(self) -> int:
        """TTL fallback for long-lived pending items."""
        if self.cfg.pending_ttl_hours <= 0:
            return 0
        cutoff = (datetime.now().astimezone() - timedelta(hours=self.cfg.pending_ttl_hours)).isoformat(timespec="seconds")
        expired = self.store.pending_older_than(cutoff, limit=50)
        if not expired:
            return 0
        threshold = self._model_threshold()
        changed = 0
        for row in expired:
            score = float(row.get("score") or 0.0)
            if score >= threshold:
                ok = self._move_row_status(row, new_status="saved", decision="ttl_save")
            else:
                ok = self._move_row_status(row, new_status="rejected", decision="ttl_skip")
            if ok:
                changed += 1
        if changed:
            self.logger.info("待观察 TTL 兜底处理完成: %d 项", changed)
        return changed

    async def _finalize(
        self,
        job: Job,
        *,
        result: TasteResult,
        source_path: Path,
        sha256: str,
        dhash: int | None = None,
        ext: str,
        mime: str,
        width: int,
        height: int,
        source: str,
        source_type: str,
        frame_time: float | None,
    ) -> None:
        outcome = self._decision_outcome(job, result)
        if (
            self.cfg.watermark_detect
            and source_type == "image"
            and outcome.status != "rejected"
        ):
            try:
                wm = await asyncio.to_thread(self._watermark.detect_path, source_path)
                outcome = apply_watermark_override(outcome, wm, self.cfg)
                if wm.severity != "none":
                    self.logger.info(
                        "四角水印命中 sha=%s severity=%s platform=%s corner=%s text=%r -> %s",
                        sha256[:12],
                        wm.severity,
                        wm.platform,
                        wm.corner,
                        wm.matched_text,
                        outcome.decision,
                    )
            except Exception:
                self.logger.exception("四角水印检测异常，继续沿用视觉判定: %s", sha256[:12])
        status = outcome.status
        if status == "rejected":
            self.store.mark_seen(
                sha256,
                status="rejected",
                score=result.score,
                margin=self._margin(result),
                latency_ms=result.inference_ms,
                dhash=dhash,
            )
            self.logger.info(
                "不收藏 %s sha=%s label=%s score=%.3f decision=%s",
                source_type,
                sha256[:12],
                result.label,
                result.score,
                outcome.decision,
            )
            return

        if status == "pending" and not self._ensure_pending_capacity():
            self.store.mark_seen(
                sha256,
                status="rejected",
                score=result.score,
                margin=self._margin(result),
                latency_ms=result.inference_ms,
                dhash=dhash,
            )
            self.logger.warning("待确认目录已达上限，媒体未保存")
            return

        target_dir = self.cfg.save_dir if status == "saved" else self.cfg.pending_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        image_id = str(uuid.uuid4())
        target = target_dir / f"{image_id}{ext}"
        try:
            if self.cfg.strip_metadata:
                await asyncio.to_thread(sanitize_image, source_path, target, ext)
            else:
                await asyncio.to_thread(_move_file, source_path, target)
            size_bytes = target.stat().st_size
        except (OSError, ImageFetchError):
            target.unlink(missing_ok=True)
            self.store.incr_meta("errors")
            self.logger.exception("写入媒体文件失败")
            return
        if size_bytes > self.cfg.max_file_bytes:
            target.unlink(missing_ok=True)
            self.store.incr_meta("errors")
            self.logger.warning("清理元数据后的媒体超过体积上限，未保存")
            return

        record = {
            "id": image_id,
            "sha256": sha256,
            "status": status,
            "source_type": source_type,
            "frame_time": frame_time,
            "file_name": target.name,
            "stored_path": str(target),
            "source": source,
            "mime": mime,
            "width": width,
            "height": height,
            "size_bytes": size_bytes,
            "sender_id": job.sender_id,
            "sender_name": job.sender_name,
            "group_id": job.group_id,
            "group_name": job.group_name,
            "message_id": job.message_id,
            "score": result.score,
            "margin": self._margin(result),
            "top_group": outcome.top_group,
            "top_prompt": "",
            "model": self.model.key,
            "model_version": self._model_version(),
            "dhash": dhash,
            "decision": outcome.decision,
            "decision_detail": json.dumps(outcome.detail, ensure_ascii=False),
            "latency_ms": result.inference_ms,
            "review_label": "",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if not self.store.record_image(record, burst_id=job.burst_id):
            target.unlink(missing_ok=True)
            self.store.incr_meta("duplicates")
            return
        if status == "saved" and self.cfg.reeval_on_save:
            await asyncio.to_thread(self.reevaluate_sender_pending, job.sender_id)
        await asyncio.to_thread(self.store.export_csv)
        if status == "saved" and self.on_saved is not None:
            try:
                await self.on_saved(job, target, record)
            except Exception:
                # The image is already stored and recorded; forwarding is a
                # best-effort side effect and must not fail the collection.
                self.logger.exception("收藏图片已保存，但自动转发失败: %s", image_id)
        self.logger.info(
            "已%s %s | %s | label=%s | score=%.3f | %.0f ms",
            "收藏" if status == "saved" else "转入缓存",
            image_id,
            source_type,
            result.label,
            result.score,
            result.inference_ms,
        )

    @staticmethod
    def _margin(result: TasteResult) -> float:
        values = sorted(result.class_scores.values(), reverse=True)
        return float(values[0] - values[1]) if len(values) >= 2 else 0.0

    async def preview(self, media: object, media_type: str = "image") -> dict[str, Any]:
        if media_type == "video":
            temp = await self._fetcher.fetch_video(
                media, self.cfg.tmp_dir, max_bytes=self.cfg.max_video_bytes
            )
            frames_dir = self.cfg.tmp_dir / f"preview_{uuid.uuid4().hex}"
            try:
                frames = await asyncio.to_thread(
                    extract_frames,
                    temp.path,
                    frames_dir,
                    max_frames=self.cfg.video_max_frames,
                    max_seconds=self.cfg.video_max_seconds,
                    fps=self.cfg.video_fps,
                    timeout_sec=self.cfg.video_extract_timeout_sec,
                )
                if not frames:
                    raise ImageFetchError("video has no frames")
                result = await self.model.classify(frames[0].path)
                return {
                    "label": result.label,
                    "score": result.score,
                    "class_scores": result.class_scores,
                    "inference_ms": result.inference_ms,
                }
            finally:
                temp.cleanup()
                shutil.rmtree(frames_dir, ignore_errors=True)

        temp = await self._fetcher.fetch(media, self.cfg.tmp_dir)
        try:
            result = await self.model.classify(temp.path)
            return {
                "label": result.label,
                "score": result.score,
                "class_scores": result.class_scores,
                "inference_ms": result.inference_ms,
            }
        finally:
            temp.cleanup()

    def review(self, prefix: str, accept: bool) -> tuple[str, dict[str, Any] | None, str]:
        rows = self.store.find_pending_prefix(prefix)
        if not rows:
            return "not_found", None, ""
        if len(rows) > 1:
            return "ambiguous", None, ""
        row = rows[0]
        path = Path(str(row.get("stored_path") or ""))
        try:
            if accept:
                target_dir = self.cfg.save_dir
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / path.name
                shutil.move(str(path), str(target))
                self.store.update_review(
                    row["id"], label="collect", status="saved",
                    file_name=target.name, stored_path=str(target),
                )
                return "ok", {**row, "file_name": target.name}, ""
            path.unlink(missing_ok=True)
            self.store.update_review(
                row["id"], label="skip", status="rejected",
                file_name="", stored_path="",
            )
            return "ok", row, ""
        except Exception as exc:  # noqa: BLE001
            return "error", row, str(exc)

    def snapshot(self) -> dict[str, Any]:
        return {
            "queue": self.queue_size(),
            "queue_capacity": self.cfg.queue_size,
            "paused": self.paused,
            "counts": self.store.counts(),
            "latency": self.store.latency_stats(200),
        }


def _move_file(src: Path, dst: Path) -> None:
    shutil.move(str(src), str(dst))
