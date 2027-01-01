"""AstrBot plugin: femboydetector image/video collector with local web review."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import mimetypes
import re
import shutil
import time
import uuid
import zipfile
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from astrbot.api import AstrBotConfig
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Forward, Image as MessageImage
from astrbot.api.message_components import Json, Node, Nodes, Reply
from astrbot.api.message_components import Video as MessageVideo
from astrbot.api.star import Context, Star, StarTools
from quart import jsonify, request, send_file

from .core.config import PluginConfig
from .core.forward_media import ForwardMediaExtractor
from .core.forwarding import (
    mask_id,
    remember_route,
    resolve_route,
    send_private_media,
)
from .core.model import TasteOnnxModel
from .core.pipeline import CuratorPipeline, Job
from .core.store import Store

PLUGIN_NAME = "astrbot_plugin_img_curator"
PLUGIN_VERSION = "2.0.0"

_FORWARD_REASON_TEXT = {
    "no_platform": "没有 aiocqhttp(OneBot v11) 平台，SnowLuma 需要通过 aiocqhttp 适配器接入",
    "no_bot": "OneBot 平台没有可用的 bot 客户端",
    "offline": "OneBot API 通道未连接（协议端 WebSocket 断开或机器人离线）",
    "ambiguous": "存在多个 OneBot 连接，无法确定用哪个机器人发送",
    "platform_missing": "指定的转发平台不存在或未加载",
    "self_id_missing": "指定的机器人 QQ 未连接到该平台",
    "api_unavailable": "OneBot API 不可用（ApiNotAvailable）",
    "network": "OneBot WebSocket 网络异常",
    "timeout": "发送超时",
    "invalid_target": "目标 QQ 号无效",
    "file_missing": "待转发的文件不存在",
    "action_failed": "协议端拒绝发送（目标不是好友、被风控或账号不可用等）",
    "error": "未预期的异常",
}


class GroupRateLimiter:
    def __init__(self, count: int, window_sec: int):
        self.count = count
        self.window = window_sec
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, group_id: str) -> bool:
        now = time.monotonic()
        hits = self._hits[group_id]
        while hits and now - hits[0] > self.window:
            hits.popleft()
        if len(hits) >= self.count:
            return False
        hits.append(now)
        return True


class Main(Star):
    """DINOv2 femboydetector collector with merged-forward support."""

    def __init__(
        self,
        context: Context,
        config: AstrBotConfig | None = None,
        data_dir: Path | None = None,
    ):
        super().__init__(context)
        self.cfg = PluginConfig.load(dict(config or {}), Path(data_dir) if data_dir else StarTools.get_data_dir(PLUGIN_NAME))
        self.cfg.ensure_directories()
        self.store = Store(self.cfg.db_path, self.cfg.csv_path)
        self.forward_to_qq = self.store.get_meta("forward_to_qq", self.cfg.forward_to_qq)
        if self.forward_to_qq and (not str(self.forward_to_qq).isdigit() or not (5 <= len(str(self.forward_to_qq)) <= 20)):
            self.logger.warning("忽略无效的 forward_to_qq: %s", self.forward_to_qq)
            self.forward_to_qq = ""
        self.model = TasteOnnxModel(self.cfg, self.logger)
        self.pipeline = CuratorPipeline(self.cfg, self.store, self.model, self.logger)
        self.pipeline.on_saved = self._forward_saved
        self.rate_limiter = GroupRateLimiter(self.cfg.rate_limit_count, self.cfg.rate_limit_window_sec)
        self._group_cache: dict[str, tuple[float, str]] = {}
        # sender QQ -> (platform_id, self_id), used only to disambiguate which
        # bot account should deliver a private auto-forward.
        self._route_hints: dict[str, tuple[str, str]] = {}
        self._warm_task: asyncio.Task | None = None
        self._model_watch_task: asyncio.Task | None = None
        self._stopping = False
        self.logger.info(
            "插件已初始化: %s | 保存目录 %s | 模型 %s",
            PLUGIN_VERSION,
            self.cfg.save_dir,
            self.model.display,
        )

    async def initialize(self) -> None:
        await self.pipeline.start()
        self._register_web_apis()
        if self.cfg.recognition_enabled:
            self._warm_task = asyncio.create_task(self._warm_model(), name="img-curator-warmup")
            if self.cfg.auto_update_model:
                self._model_watch_task = asyncio.create_task(
                    self._watch_model(), name="img-curator-model-watch"
                )
        else:
            self.logger.info("识别未启用，不加载模型")

    async def terminate(self) -> None:
        self._stopping = True
        for task in (self._warm_task, self._model_watch_task):
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._warm_task = None
        self._model_watch_task = None
        await self.pipeline.stop()
        # AstrBot may still have an in-flight listener from the about-to-be
        # replaced instance.  Do not close SQLite underneath it immediately.
        asyncio.create_task(self._close_store_later(), name="img-curator-close-store")

    async def _close_store_later(self) -> None:
        await asyncio.sleep(60)
        self.store.close()

    async def _warm_model(self) -> None:
        try:
            await self.model.ensure_ready()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            self.logger.error("模型预热失败: %s", exc)

    async def _watch_model(self) -> None:
        await asyncio.sleep(15)
        while not self._stopping:
            try:
                changed = await self.model.update()
                if changed:
                    self.logger.info("检测到模型更新并已切换")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.logger.warning("模型自动更新检查失败: %s", exc)
            await asyncio.sleep(self.cfg.model_update_interval_sec)

    @filter.event_message_type(filter.EventMessageType.GROUP_MESSAGE)
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def on_group_image(self, event: AstrMessageEvent) -> None:
        if self._stopping:
            return
        self._remember_event_route(event)
        if not self.cfg.enabled or _looks_like_our_command(event.message_str):
            return
        if event.get_self_id() and event.get_sender_id() == event.get_self_id():
            return
        group_id = str(event.get_group_id() or "")
        if not group_id or not self.cfg.group_allowed(group_id):
            return
        group_name = await self._resolve_group_name(event, group_id)
        self._record_group_member(event, group_id, group_name)
        await self._enqueue_event_media(event, group_id, group_name, private=False)

    @filter.event_message_type(filter.EventMessageType.PRIVATE_MESSAGE)
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def on_private_message(self, event: AstrMessageEvent) -> None:
        if self._stopping:
            return
        self._remember_event_route(event)
        if not self.cfg.enabled or _looks_like_our_command(event.message_str):
            return
        if event.get_self_id() and event.get_sender_id() == event.get_self_id():
            return
        await self._enqueue_event_media(event, "", "私聊", private=True)

    async def _enqueue_event_media(
        self,
        event: AstrMessageEvent,
        group_id: str,
        group_name: str,
        *,
        private: bool,
    ) -> None:
        if not self.cfg.recognition_enabled or self.pipeline.paused:
            return
        message_id = str(getattr(event.message_obj, "message_id", "") or "")
        direct = _collect_media(event)
        refs = []
        if _has_forward(event):
            extractor = ForwardMediaExtractor(event.bot, self.logger)
            try:
                refs = await extractor.from_event(event)
            except Exception:
                self.logger.exception("解析合并聊天记录失败")
        if not direct and not refs and _is_flash_message(event) and message_id:
            try:
                flash = ForwardMediaExtractor(event.bot, self.logger)
                refs = await flash.from_message_id(message_id)
                if refs:
                    self.logger.info("闪照已通过 get_msg 解析: media=%d", len(refs))
            except Exception:
                self.logger.exception("解析闪照失败")
        items = [(component, kind, event.get_sender_id(), event.get_sender_name()) for component, kind in direct]
        if direct and event.get_sender_name() and not self._stopping:
            fixed = self.store.backfill_sender_by_name(
                str(event.get_sender_name() or ""), str(event.get_sender_id() or "")
            )
            if fixed:
                self.logger.info("按昵称补全历史合并记录 QQ: %s -> %s（%d 条）", event.get_sender_name(), event.get_sender_id(), fixed)
        forward_items = []
        for ref in refs:
            name = ref.sender_name or event.get_sender_name()
            uid = ref.sender_id or event.get_sender_id()
            alias = self.store.sender_id_for_alias(name) if name else ""
            if alias and (not uid or uid == "1094950020"):
                uid = alias
            forward_items.append((ref.component, ref.media_type, uid, name))
        items += forward_items
        if not items:
            return
        # One token per incoming message, not per media.  A single merged
        # record often contains dozens of images; counting each image as a
        # separate request made bulk re-imports hit the limiter immediately.
        # Private messages are owner-driven and are not rate limited.
        if group_id and not self.rate_limiter.allow(group_id):
            self.logger.warning("触发频率限制，媒体已跳过")
            return
        burst_id = uuid.uuid4().hex[:12] if len(items) > 1 else ""
        for component, media_type, sender_id, sender_name in items:
            await self.pipeline.enqueue(
                Job(
                    image=component,
                    media_type=media_type,
                    sender_id=str(sender_id or ""),
                    sender_name=str(sender_name or ""),
                    group_id=group_id,
                    group_name=group_name,
                    message_id=message_id,
                    burst_id=burst_id,
                )
            )

    def _register_web_apis(self) -> None:
        routes = (
            ("curator/images", self.api_images, ["GET"]),
            ("curator/image/<image_id>", self.api_image, ["GET"]),
            ("curator/thumb/<image_id>", self.api_thumb, ["GET"]),
            ("curator/label", self.api_label, ["POST"]),
            ("curator/labels/batch", self.api_batch_label, ["POST"]),
            ("curator/sender", self.api_set_sender, ["POST"]),
            ("curator/resolve_names", self.api_resolve_names, ["POST"]),
            ("curator/delete", self.api_delete_images, ["POST"]),
            ("curator/delete_skip", self.api_delete_skip, ["POST"]),
            ("curator/users", self.api_users, ["GET"]),
            ("curator/ranking", self.api_ranking, ["GET"]),
            ("curator/aliases", self.api_aliases, ["GET"]),
            ("curator/aliases", self.api_set_alias, ["POST"]),
            ("curator/export/summary", self.api_export_summary, ["GET"]),
            ("curator/export/batches", self.api_export_batches, ["GET"]),
            ("curator/export", self.api_export, ["GET"]),
        )
        for path, handler, methods in routes:
            self.context.register_web_api(
                f"/{PLUGIN_NAME}/{path}", handler, methods, f"Femboy dataset: {path}"
            )

    @staticmethod
    def _int_arg(name: str, default: int, minimum: int, maximum: int) -> int:
        try:
            return max(minimum, min(int(request.args.get(name, default)), maximum))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _float_arg(name: str, default: float | None = None) -> float | None:
        raw = request.args.get(name)
        if raw in (None, ""):
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def _image_url(self, image_id: str) -> str:
        return f"/api/v1/plugins/extensions/{PLUGIN_NAME}/curator/image/{image_id}"

    async def api_images(self):
        args = request.args
        limit = self._int_arg("limit", 24, 1, 96)
        offset = self._int_arg("offset", 0, 0, 10_000_000)
        sort = args.get("sort", "created_desc")
        if sort not in {"created_desc", "created_asc", "score_desc", "score_asc", "uncertain", "sender_asc"}:
            sort = "created_desc"
        kwargs = {
            "user": args.get("user", ""),
            "label": args.get("label", ""),
            "status": args.get("status", ""),
            "q": args.get("q", ""),
            "since": args.get("since", ""),
            "until": args.get("until", ""),
            "min_score": self._float_arg("min_score"),
            "max_score": self._float_arg("max_score"),
            "reviewed": args.get("reviewed", ""),
            "repost": args.get("repost", ""),
            "exported": args.get("exported", ""),
            "decision": args.get("decision", ""),
            "limit": limit,
            "offset": offset,
            "sort": sort,
        }
        rows = self.store.list_images(**kwargs)
        safe_fields = (
            "id", "label", "status", "score", "sender_id", "sender_name",
            "group_id", "group_name", "created_at", "reviewed_at", "source_type",
            "width", "height", "size_bytes", "top_group", "review_label",
            "decision", "decision_detail", "is_repost", "distinct_senders",
            "distinct_groups", "exported_batch_id", "exported_at", "model_version",
        )
        rows = [
            {**{key: row.get(key) for key in safe_fields}, "url": self._image_url(row["id"])}
            for row in rows
        ]
        total = self.store.count_images(
            user=kwargs["user"], label=kwargs["label"], status=kwargs["status"],
            q=kwargs["q"], since=kwargs["since"], until=kwargs["until"],
            min_score=kwargs["min_score"], max_score=kwargs["max_score"],
            reviewed=kwargs["reviewed"], repost=kwargs["repost"],
            exported=kwargs["exported"], decision=kwargs["decision"],
        )
        return jsonify({"items": rows, "total": total, "limit": limit, "offset": offset})

    def _image_payload(self, image_id: str, max_side: int | None) -> dict:
        row = self.store.get_image(image_id)
        if not row:
            raise FileNotFoundError("not found")
        path = Path(str(row.get("stored_path") or "")).resolve()
        poster = Path(str(row.get("poster_path") or "")).resolve() if row.get("poster_path") else None
        root = self.cfg.data_dir.resolve()
        if max_side is not None and poster and poster.is_file() and root in poster.parents:
            path = poster
        if not path.is_file() or root not in path.parents:
            raise FileNotFoundError("file missing")
        if max_side is None:
            mime = mimetypes.guess_type(path.name)[0] or str(row.get("mime") or "image/jpeg")
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            return {"data_url": f"data:{mime};base64,{data}", "media_type": str(row.get("source_type") or "image")}
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((max_side, max_side))
            out = io.BytesIO()
            im.save(out, "JPEG", quality=82, optimize=True)
        data = base64.b64encode(out.getvalue()).decode("ascii")
        return {"data_url": f"data:image/jpeg;base64,{data}"}

    async def api_image(self, image_id: str):
        try:
            return jsonify(await asyncio.to_thread(self._image_payload, image_id, None))
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception:
            return jsonify({"error": "图片无法读取"}), 422

    async def api_thumb(self, image_id: str):
        try:
            return jsonify(await asyncio.to_thread(self._image_payload, image_id, 520))
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404
        except Exception:
            return jsonify({"error": "图片无法读取"}), 422

    def _apply_label(self, row: dict, label: str) -> dict:
        if label not in {"collect", "suspicious", "skip", "unlabeled"}:
            raise ValueError("invalid label")
        image_id = str(row["id"])
        path = Path(str(row.get("stored_path") or "")).resolve()
        root = self.cfg.data_dir.resolve()
        has_file = path.is_file() and root in path.parents

        if label == "skip":
            # A manual skip is a negative training label, not a delete.
            # Keep the bytes in skip/ so the dataset export can include them.
            target = path
            poster_target = None
            poster = Path(str(row.get("poster_path") or "")) if row.get("poster_path") else None
            if has_file:
                self.cfg.skip_dir.mkdir(parents=True, exist_ok=True)
                target = self.cfg.skip_dir / path.name
                if path != target:
                    shutil.move(str(path), str(target))
                if poster and poster.is_file() and root in poster.resolve().parents:
                    poster_target = self.cfg.skip_dir / poster.name
                    shutil.move(str(poster), str(poster_target))
            self.store.update_review(
                image_id, label="skip", status="rejected",
                file_name=target.name if has_file else "",
                stored_path=str(target) if has_file else "",
                poster_path=str(poster_target) if poster_target else None,
            )
            return {
                "ok": True, "id": image_id, "label": "skip", "status": "rejected",
                "removed": False, "moved": has_file,
            }

        if label == "collect" and has_file and row.get("status") != "saved":
            self.cfg.save_dir.mkdir(parents=True, exist_ok=True)
            target = self.cfg.save_dir / path.name
            if path != target:
                shutil.move(str(path), str(target))
            poster = Path(str(row.get("poster_path") or "")) if row.get("poster_path") else None
            poster_target = None
            if poster and poster.is_file() and root in poster.resolve().parents:
                poster_target = self.cfg.save_dir / poster.name
                shutil.move(str(poster), str(poster_target))
            self.store.update_review(
                image_id, label="collect", status="saved",
                file_name=target.name, stored_path=str(target),
                poster_path=str(poster_target) if poster_target else None,
            )
            reeval = (
                self.pipeline.reevaluate_sender_pending(str(row.get("sender_id") or ""))
                if self.cfg.reeval_on_save
                else 0
            )
            return {
                "ok": True, "id": image_id, "label": "collect", "status": "saved",
                "moved": True, "reevaluated": reeval,
            }

        if label == "collect" and not has_file:
            raise ValueError("image file is not available")

        self.store.set_review_label(image_id, label)
        return {
            "ok": True, "id": image_id, "label": label,
            "status": row.get("status") or "", "removed": False,
        }

    async def api_label(self):
        body = await request.get_json() or {}
        row = self.store.get_image(str(body.get("id", "")))
        if not row:
            return jsonify({"error": "not found"}), 404
        try:
            result = await asyncio.to_thread(self._apply_label, row, str(body.get("label", "")))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    async def api_batch_label(self):
        body = await request.get_json() or {}
        label = str(body.get("label", ""))
        ids = body.get("ids")
        if label not in {"collect", "suspicious", "skip", "unlabeled"}:
            return jsonify({"error": "invalid label"}), 400
        if not isinstance(ids, list) or not ids:
            return jsonify({"error": "ids must be a non-empty array"}), 400
        if len(ids) > 500:
            return jsonify({"error": "最多一次修改 500 张图片"}), 400
        ok = 0
        failed: list[dict] = []
        for raw_id in ids:
            image_id = str(raw_id)
            row = self.store.get_image(image_id)
            if not row:
                failed.append({"id": image_id, "error": "not found"})
                continue
            try:
                await asyncio.to_thread(self._apply_label, row, label)
                ok += 1
            except Exception as exc:  # noqa: BLE001
                failed.append({"id": image_id, "error": str(exc)})
        return jsonify({"ok": ok, "failed": failed, "total": len(ids), "label": label})

    async def api_set_sender(self):
        body = await request.get_json() or {}
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids:
            return jsonify({"error": "ids must be a non-empty array"}), 400
        if len(ids) > 500:
            return jsonify({"error": "最多一次修改 500 张图片"}), 400
        try:
            updated = await asyncio.to_thread(
                self.store.set_sender_for_images,
                [str(item) for item in ids],
                str(body.get("sender_id", "")),
                str(body.get("sender_name", "")),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "updated": updated, "total": len(ids)})

    async def api_users(self):
        """Backward-compatible endpoint: collect-only ranking."""
        return jsonify(self.store.ranking(limit=50, min_samples=1))

    async def api_ranking(self):
        threshold_raw = self._float_arg("threshold", 0.6)
        threshold = 0.6 if threshold_raw is None else max(0.0, min(1.0, threshold_raw))
        range_days = self._int_arg("range_days", 0, 0, 3650)
        min_samples = self._int_arg("min_samples", 0, 0, 100000)
        sort = request.args.get("sort", "high_count")
        if sort not in {"collect_count", "high_count", "high_ratio", "avg_score"}:
            sort = "high_count"
        limit = self._int_arg("limit", 50, 1, 200)
        offset = self._int_arg("offset", 0, 0, 1_000_000)
        result = self.store.ranking(
            threshold=threshold, range_days=range_days, min_samples=min_samples,
            sort=sort, q=request.args.get("q", ""), limit=limit, offset=offset,
        )
        for item in result.get("items", []):
            uid = str(item.get("sender_id") or "")
            item["avatar_url"] = (
                f"https://q1.qlogo.cn/g?b=qq&nk={uid}&s=100" if uid.isdigit() and len(uid) >= 5 else ""
            )
            item["groups"] = self.store.groups_for_identity(uid, str(item.get("sender_name") or ""))
        result.update({
            "range_days": range_days, "sort": sort, "limit": limit, "offset": offset,
            "legacy_unknown": self.store.legacy_unknown_senders(),
        })
        return jsonify(result)

    @staticmethod
    def _readable_media(path: Path, source_type: str = "") -> bool:
        if source_type == "video" or path.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}:
            return path.is_file() and path.stat().st_size > 0
        try:
            with Image.open(path) as im:
                im.verify()
            return True
        except Exception:
            return False

    @staticmethod
    def _export_labels() -> list[str]:
        raw = request.args.get("labels", "collect,suspicious,skip")
        allowed = {"collect", "suspicious", "skip"}
        return [item for item in raw.split(",") if item in allowed]

    def _onebot_client(self):
        manager = getattr(self.context, "platform_manager", None)
        for platform in getattr(manager, "platform_insts", []) or []:
            bot = getattr(platform, "bot", None)
            if bot is None and hasattr(platform, "get_client"):
                try:
                    bot = platform.get_client()
                except Exception:
                    bot = None
            if bot is not None and hasattr(bot, "call_action"):
                return bot
        return None

    def _delete_row_files(self, rows: list[dict]) -> tuple[int, int, int]:
        removed = 0
        failed = 0
        total_bytes = 0
        root = self.cfg.data_dir.resolve()
        for row in rows:
            paths = [Path(str(row.get("stored_path") or ""))]
            if row.get("poster_path"):
                paths.append(Path(str(row["poster_path"])))
            for raw_path in paths:
                path = raw_path.resolve()
                if not path.is_file() or root not in path.parents:
                    continue
                try:
                    size = path.stat().st_size
                    path.unlink()
                    removed += 1
                    total_bytes += size
                except OSError:
                    failed += 1
        return removed, total_bytes, failed

    async def api_delete_images(self):
        body = await request.get_json() or {}
        ids = body.get("ids")
        if not isinstance(ids, list) or not ids:
            return jsonify({"error": "ids must be a non-empty array"}), 400
        if len(ids) > 1000:
            return jsonify({"error": "最多一次删除 1000 张图片"}), 400
        rows = [row for row in (self.store.get_image(str(i)) for i in ids) if row]
        removed_files, total_bytes, failed_files = await asyncio.to_thread(self._delete_row_files, rows)
        deleted = self.store.delete_images([str(i) for i in ids])
        await asyncio.to_thread(self.store.export_csv)
        return jsonify({
            "ok": True, "deleted": deleted, "files_removed": removed_files,
            "failed_files": failed_files, "size_bytes": total_bytes,
        })

    async def api_delete_skip(self):
        rows = self.store.skip_images()
        removed_files, total_bytes, failed_files = await asyncio.to_thread(self._delete_row_files, rows)
        deleted = self.store.delete_images([str(row["id"]) for row in rows])
        await asyncio.to_thread(self.store.export_csv)
        return jsonify({
            "ok": True, "deleted": deleted, "files_removed": removed_files,
            "failed_files": failed_files, "size_bytes": total_bytes,
        })

    async def api_resolve_names(self):
        bot = self._onebot_client()
        if bot is None:
            return jsonify({"error": "没有可用的 OneBot 适配器"}), 503
        users = self.store.users_missing_nickname()
        resolved = []
        failed = []
        updated = 0
        for uid in users:
            if not uid.isdigit():
                continue
            try:
                response = await asyncio.wait_for(
                    bot.call_action("get_stranger_info", user_id=int(uid), no_cache=False),
                    timeout=10,
                )
                data = response.get("data") if isinstance(response, dict) else None
                info = data if isinstance(data, dict) else response
                nickname = ""
                if isinstance(info, dict):
                    nickname = str(info.get("nick") or info.get("nickname") or info.get("card") or "").strip()
                if not nickname:
                    failed.append({"sender_id": uid, "error": "empty nickname"})
                    continue
                n = self.store.set_sender_nickname(uid, nickname)
                if nickname not in {"QQ用户", "未知用户"}:
                    n += self.store.set_sender_alias(nickname, uid)
                updated += n
                resolved.append({"sender_id": uid, "nickname": nickname, "updated": n})
            except Exception as exc:  # noqa: BLE001
                failed.append({"sender_id": uid, "error": str(exc)})
        return jsonify({"ok": True, "resolved": resolved, "failed": failed, "updated": updated})

    async def api_aliases(self):
        return jsonify(self.store.list_sender_aliases())

    async def api_set_alias(self):
        body = await request.get_json() or {}
        try:
            updated = await asyncio.to_thread(
                self.store.set_sender_alias,
                str(body.get("nickname", "")), str(body.get("sender_id", "")),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"ok": True, "updated": updated})

    async def api_export_batches(self):
        return jsonify({"items": self.store.list_export_batches(20)})

    async def api_export_summary(self):
        labels = self._export_labels()
        mode = request.args.get("mode", "dataset")
        only_reviewed = request.args.get("only_reviewed", "0" if mode == "sender" else "1") not in {"0", "false", "False"}
        only_unexported = request.args.get("only_unexported", "0") in {"1", "true", "True"}
        exclude_repost = request.args.get("exclude_repost", "0") in {"1", "true", "True"}
        sender_id = request.args.get("sender_id", "").strip()
        rows = self.store.export_rows(
            labels=labels,
            since=request.args.get("since", ""),
            until=request.args.get("until", ""),
            include_missing=True,
            only_reviewed=only_reviewed,
            only_unexported=only_unexported,
            exclude_repost=exclude_repost,
            sender_id=sender_id,
        )
        dedupe = request.args.get("dedupe", "1") not in {"0", "false", "False"}
        seen: set[str] = set()
        counts = {label: 0 for label in labels}
        available = 0
        missing = 0
        total_bytes = 0
        duplicates = 0
        hard_examples = 0
        root = self.cfg.data_dir.resolve()
        for row in rows:
            label = (row.get("review_label") or "") if only_reviewed else (row.get("review_label") or row.get("top_group") or "")
            if label not in counts:
                continue
            if dedupe and row.get("sha256"):
                if row["sha256"] in seen:
                    duplicates += 1
                    continue
                seen.add(row["sha256"])
            path = Path(str(row.get("stored_path") or "")).resolve()
            if not path.is_file() or root not in path.parents or not self._readable_media(path, str(row.get("source_type") or "")):
                missing += 1
                continue
            counts[label] += 1
            available += 1
            if (row.get("review_label") or "") and (row.get("review_label") != row.get("top_group")):
                hard_examples += 1
            total_bytes += path.stat().st_size
        return jsonify({
            "labels": labels, "counts": counts, "total": available,
            "missing": missing, "duplicates": duplicates, "size_bytes": total_bytes,
            "hard_examples": hard_examples, "only_reviewed": only_reviewed,
            "only_unexported": only_unexported, "exclude_repost": exclude_repost,
            "sender_id": sender_id,
        })

    async def api_export(self):
        labels = self._export_labels()
        if not labels:
            return jsonify({"error": "请至少选择一个标注"}), 400
        mode = request.args.get("mode", "dataset")
        sender_id = request.args.get("sender_id", "").strip()
        if sender_id and mode == "dataset":
            mode = "sender"
        only_reviewed = request.args.get("only_reviewed", "0" if mode == "sender" else "1") not in {"0", "false", "False"}
        only_unexported = request.args.get("only_unexported", "0") in {"1", "true", "True"}
        exclude_repost = request.args.get("exclude_repost", "0") in {"1", "true", "True"}
        mark_exported = request.args.get("mark_exported", "0" if mode == "sender" else "1") not in {"0", "false", "False"}
        rows = self.store.export_rows(
            labels=labels,
            since=request.args.get("since", ""),
            until=request.args.get("until", ""),
            include_missing=True,
            only_reviewed=only_reviewed,
            only_unexported=only_unexported,
            exclude_repost=exclude_repost,
            sender_id=sender_id,
        )
        dedupe = request.args.get("dedupe", "1") not in {"0", "false", "False"}
        include_missing = request.args.get("include_missing", "0") in {"1", "true", "True"}
        root = self.cfg.data_dir.resolve()
        seen: set[str] = set()
        selected: list[tuple[dict, Path, str]] = []
        counts = {label: 0 for label in labels}
        missing = 0
        for row in rows:
            label = (row.get("review_label") or "") if only_reviewed else (row.get("review_label") or row.get("top_group") or "")
            if label not in labels:
                continue
            if dedupe and row.get("sha256"):
                if row["sha256"] in seen:
                    continue
                seen.add(row["sha256"])
            path = Path(str(row.get("stored_path") or "")).resolve()
            if not path.is_file() or root not in path.parents or not self._readable_media(path, str(row.get("source_type") or "")):
                missing += 1
                continue
            selected.append((row, path, label))
            counts[label] += 1
        if not selected and not include_missing:
            return jsonify({"error": "没有可导出的有效图片"}), 400

        self.cfg.tmp_dir.mkdir(parents=True, exist_ok=True)
        batch_id = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        target = self.cfg.tmp_dir / f"{batch_id}.zip"
        flat_sender = mode == "sender"

        def build_zip() -> None:
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
                meta = io.StringIO()
                writer = csv.writer(meta)
                writer.writerow([
                    "image_id", "label", "review_label", "top_group", "status", "decision",
                    "is_repost", "sender_id", "sender_name", "group_id", "group_name", "score", "created_at",
                ])
                manifest_lines: list[str] = []
                for index, (row, path, label) in enumerate(selected, 1):
                    short_sha = (row.get("sha256") or row["id"])[:16]
                    safe_name = f"{index:05d}_{short_sha}{path.suffix.lower() or '.jpg'}"
                    arc_name = safe_name if flat_sender else f"{label}/{safe_name}"
                    zf.write(path, arc_name)
                    writer.writerow([
                        row.get("id"), label, row.get("review_label"), row.get("top_group"),
                        row.get("status"), row.get("decision"), row.get("is_repost"),
                        row.get("sender_id"), row.get("sender_name"),
                        row.get("group_id"), row.get("group_name"),
                        row.get("score"), row.get("created_at"),
                    ])
                    manifest_lines.append(json.dumps({
                        "file": arc_name,
                        "image_id": row.get("id"),
                        "label": label,
                        "review_label": row.get("review_label") or "",
                        "model_label": row.get("top_group") or "",
                        "is_hard_example": bool((row.get("review_label") or "") and row.get("review_label") != row.get("top_group")),
                        "is_repost": bool(row.get("is_repost")),
                        "score": row.get("score"),
                        "sha256": row.get("sha256") or "",
                    }, ensure_ascii=False))
                zf.writestr("metadata.csv", meta.getvalue())
                zf.writestr("manifest.jsonl", "\n".join(manifest_lines) + ("\n" if manifest_lines else ""))

        try:
            await asyncio.to_thread(build_zip)
        except Exception:
            target.unlink(missing_ok=True)
            raise
        if mark_exported and selected and mode != "sender":
            await asyncio.to_thread(
                self.store.create_export_batch,
                batch_id=batch_id,
                mode="incremental" if only_unexported else "full",
                labels=labels,
                only_reviewed=only_reviewed,
                counts=counts,
                image_ids=[row["id"] for row, _, _ in selected],
            )
        asyncio.create_task(self._cleanup_export(target))
        if mode == "sender" and sender_id:
            safe_sid = "".join(ch for ch in sender_id if ch.isalnum() or ch in ("_", "-"))[:32] or "sender"
            download_name = f"sender_{safe_sid}.zip"
        else:
            download_name = f"{batch_id}.zip"
        return await send_file(
            str(target), mimetype="application/zip",
            as_attachment=True, attachment_filename=download_name,
        )

    @staticmethod
    async def _cleanup_export(path: Path) -> None:
        await asyncio.sleep(600)
        path.unlink(missing_ok=True)

    def _remember_event_route(self, event: AstrMessageEvent) -> None:
        remember_route(
            self._route_hints,
            str(event.get_sender_id() or ""),
            str(event.get_platform_id() or ""),
            str(event.get_self_id() or ""),
        )

    def _forward_meta(self, key: str) -> str:
        try:
            return str(self.store.get_meta(key, "") or "").strip()
        except Exception:
            self.logger.debug("读取转发路由元数据失败: %s", key, exc_info=True)
            return ""

    def _forward_preferences(
        self, target: str
    ) -> tuple[str, str, tuple[str, str] | None]:
        """Config wins, then the route captured by ``/imgfilter forward_to``."""
        platform_id = str(self.cfg.forward_platform_id or "").strip()
        self_id = str(self.cfg.forward_self_id or "").strip()
        if not platform_id and not self_id:
            platform_id = self._forward_meta("forward_platform_id")
            self_id = self._forward_meta("forward_self_id")
        return platform_id, self_id, self._route_hints.get(str(target or ""))

    def _forward_route_label(self) -> str:
        platform_id, self_id, _ = self._forward_preferences(self.forward_to_qq)
        if not platform_id and not self_id:
            return "自动选择（仅在唯一连接时发送）"
        return (
            f"平台 {platform_id or '自动'} / 机器人 "
            f"{mask_id(self_id) if self_id else '自动'}"
        )

    async def _forward_saved(self, job, path: Path, record: dict) -> None:
        target = str(self.forward_to_qq or "").strip()
        if not target:
            return
        media_type = "video" if record.get("source_type") == "video" else "image"
        media_label = "视频" if media_type == "video" else "图片"
        try:
            await self._forward_private_media(target, Path(path), media_type)
        except asyncio.CancelledError:
            raise
        except Exception:
            # The image/video is already stored and recorded at this point.
            # Forwarding must never turn a successful collection into a failure.
            self.logger.exception("自动转发收藏%s时发生未预期异常，收藏记录不受影响", media_label)

    async def _forward_private_media(self, target: str, path: Path, media_type: str) -> None:
        media_label = "视频" if media_type == "video" else "图片"
        if not target.isdigit() or not (5 <= len(target) <= 20):
            self.logger.warning("自动转发跳过：forward_to_qq 不是合法的 QQ 号")
            return
        platform_id, self_id, hint = self._forward_preferences(target)
        resolution = resolve_route(
            self.context, platform_id=platform_id, self_id=self_id, hint=hint
        )
        if resolution.endpoint is None:
            reason = _FORWARD_REASON_TEXT.get(resolution.reason, resolution.reason or "未知原因")
            detail = f"；{resolution.detail}" if resolution.detail else ""
            candidates = (
                f"；候选={', '.join(resolution.candidates)}" if resolution.candidates else ""
            )
            self.logger.warning(
                "自动转发收藏%s失败：%s%s%s（目标 QQ %s）",
                media_label, reason, detail, candidates, mask_id(target),
            )
            return

        endpoint = resolution.endpoint
        result = await send_private_media(self.context, endpoint, target, path, media_type)
        route = f"平台 {endpoint.platform_id or '?'} / 机器人 {mask_id(endpoint.self_id)}"
        if result.ok:
            api = "官方接口" if result.via == "official" else "OneBot API"
            self.logger.info(
                "已自动转发收藏%s到 QQ %s（%s，%s）",
                media_label, mask_id(target), route, api,
            )
            return
        reason = _FORWARD_REASON_TEXT.get(result.reason, result.reason or "未知原因")
        detail = f"；{result.detail}" if result.detail else ""
        api = {"official": "官方接口", "onebot": "OneBot API"}.get(result.via, "未知接口")
        self.logger.warning(
            "自动转发收藏%s失败：%s%s（目标 QQ %s，%s，%s）",
            media_label, reason, detail, mask_id(target), route, api,
        )

    def _record_group_member(self, event: AstrMessageEvent, group_id: str, group_name: str) -> None:
        sender_id = str(event.get_sender_id() or "")
        raw = getattr(event.message_obj, "raw_message", None)
        raw_sender = raw.get("sender") if hasattr(raw, "get") else None
        if not isinstance(raw_sender, dict):
            raw_sender = {}
        nickname = str(raw_sender.get("nickname") or event.get_sender_name() or "")
        card = str(raw_sender.get("card") or "")
        raw_group = raw.get("group_name") if hasattr(raw, "get") else ""
        try:
            self.store.record_group_member(
                sender_id=sender_id,
                group_id=group_id,
                group_name=group_name or str(raw_group or ""),
                nickname=nickname,
                card=card,
            )
        except Exception:
            if not self._stopping:
                self.logger.exception("保存群成员信息失败")

    async def _resolve_group_name(self, event: AstrMessageEvent, group_id: str) -> str:
        now = time.monotonic()
        cached = self._group_cache.get(group_id)
        if cached and now - cached[0] < 3600:
            return cached[1]
        group = None
        try:
            group = await asyncio.wait_for(event.get_group(), timeout=5)
        except Exception:
            group = getattr(event.message_obj, "group", None)
        name = str(getattr(group, "group_name", "") or "") if group is not None else ""
        self._group_cache[group_id] = (now, name)
        return name

    @filter.command_group("imgfilter")
    def imgfilter(self):
        """本地图片筛选管理（仅管理员）。"""

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("status")
    async def cmd_status(self, event: AstrMessageEvent):
        event.stop_event()
        snap = self.pipeline.snapshot()
        ms = self.model.status()
        state = "已暂停" if snap["paused"] else "运行中"
        route_suffix = f"（{self._forward_route_label()}）" if self.forward_to_qq else ""
        yield event.plain_result(
            f"图片筛选：{state} | 识别：{'开' if self.cfg.recognition_enabled else '关'}\n"
            f"队列：{snap['queue']}/{snap['queue_capacity']}\n"
            f"模型：{ms['model']} [{ms['state']}] {ms['weights_mb']} MB\n"
            f"自动转发：{self.forward_to_qq or '关闭'}{route_suffix}\n"
            f"审核/导出：AstrBot 管理界面 → 插件 → 可视化视图\n"
            f"目录：{self.cfg.save_dir}"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("model")
    async def cmd_model(self, event: AstrMessageEvent, action: str = ""):
        event.stop_event()
        act = action.strip().lower()
        if act in {"update", "pull", "更新"}:
            try:
                changed = await self.model.update(force=True)
                yield event.plain_result("模型已更新。" if changed else "模型已是最新版本。")
            except Exception as exc:  # noqa: BLE001
                yield event.plain_result(f"模型更新失败：{exc}")
            return
        if act in {"load", "reload", "加载"}:
            try:
                await self.model.ensure_ready()
            except Exception as exc:  # noqa: BLE001
                yield event.plain_result(f"模型加载失败：{exc}")
                return
        ms = self.model.status()
        yield event.plain_result(
            f"模型：{ms['model']} [{ms['state']}]\n"
            f"仓库：{ms['repo']} | 文件：{ms['files_present']}/{ms['files_expected']}\n"
            f"目录：{ms['dir']}\n"
            f"加载：{ms['load_ms']} ms | 类别：{', '.join(ms['class_names']) or '未加载'}\n"
            f"自动更新：{'开' if ms.get('auto_update') else '关'} | revision {ms.get('revision')}\n"
            f"最近检查：{ms.get('last_check') or '—'} | 最近更新：{ms.get('last_update') or '—'}\n"
            f"错误：{ms['error'] or '—'} | 更新错误：{ms.get('update_error') or '—'}"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("stats")
    async def cmd_stats(self, event: AstrMessageEvent):
        event.stop_event()
        snap = self.pipeline.snapshot()
        c = snap["counts"]
        lat = snap["latency"]
        yield event.plain_result(
            f"已识别 {c.get('recognized', 0)}：收藏 {c.get('saved', 0)}，缓存 {c.get('pending', 0)}，"
            f"不收藏 {c.get('rejected', 0)}\n"
            f"重复 {c.get('duplicates', 0)}，错误 {c.get('errors', 0)}\n"
            f"推理：平均 {lat['avg_ms']:.1f} ms，P95 {lat['p95_ms']:.1f} ms"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("pause")
    async def cmd_pause(self, event: AstrMessageEvent):
        event.stop_event()
        self.pipeline.paused = True
        self.store.set_paused(True)
        yield event.plain_result("已暂停识别。")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("resume")
    async def cmd_resume(self, event: AstrMessageEvent):
        event.stop_event()
        self.pipeline.paused = False
        self.store.set_paused(False)
        yield event.plain_result("已恢复识别。")

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("test")
    async def cmd_test(self, event: AstrMessageEvent):
        event.stop_event()
        if not self.cfg.recognition_enabled:
            yield event.plain_result("识别当前未启用。")
            return
        media = _collect_media(event)
        if not media:
            yield event.plain_result("请附带一张图片/短视频。")
            return
        try:
            result = await self.pipeline.preview(media[0][0], media[0][1])
        except Exception as exc:  # noqa: BLE001
            yield event.plain_result(f"测试失败：{exc}")
            return
        scores = " ".join(f"{k}={v:.3f}" for k, v in result["class_scores"].items())
        yield event.plain_result(
            f"label={result['label']} score={result['score']:.3f} {scores}\n"
            f"推理 {result['inference_ms']:.0f} ms；未保存。"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("pending")
    async def cmd_pending(self, event: AstrMessageEvent):
        event.stop_event()
        rows = self.store.recent_pending(10)
        if not rows:
            yield event.plain_result("没有缓存中的图片。")
            return
        lines = [f"缓存 {self.store.count_status('pending')} 张，最近："]
        for row in rows:
            lines.append(f"{row['id'][:8]}  {row['score']:.3f}  {row['created_at']}")
        lines.append("用网页或 /imgfilter confirm|reject <ID前缀> 审核。")
        yield event.plain_result("\n".join(lines))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("confirm")
    async def cmd_confirm(self, event: AstrMessageEvent, image_id: str = ""):
        event.stop_event()
        yield event.plain_result(self._do_review(image_id, True))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("reject")
    async def cmd_reject(self, event: AstrMessageEvent, image_id: str = ""):
        event.stop_event()
        yield event.plain_result(self._do_review(image_id, False))

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("forward_to")
    async def cmd_forward_to(self, event: AstrMessageEvent, target: str = ""):
        """设置自动转发收藏图片的 QQ；输入 off 关闭。"""
        event.stop_event()
        value = (target or "").strip()
        if value.lower() in {"off", "none", "0", "关闭", ""}:
            self.forward_to_qq = ""
            self.store.set_meta("forward_to_qq", "")
            yield event.plain_result("已关闭收藏图片自动转发。")
            return
        if not value.isdigit() or not (5 <= len(value) <= 20):
            yield event.plain_result("QQ 号必须是 5-20 位数字。")
            return
        self.forward_to_qq = value
        self.store.set_meta("forward_to_qq", value)
        # Remember which bot instance received this command so that a later
        # auto-forward uses the same platform/QQ even when several OneBot
        # services are connected.
        platform_id = str(event.get_platform_id() or "")
        self_id = str(event.get_self_id() or "")
        if platform_id and self_id:
            self.store.set_meta("forward_platform_id", platform_id)
            self.store.set_meta("forward_self_id", self_id)
        yield event.plain_result(
            f"已设置收藏图片自动转发到 QQ {value}（{self._forward_route_label()}）。"
        )

    @filter.permission_type(filter.PermissionType.ADMIN)
    @imgfilter.command("help")
    async def cmd_help(self, event: AstrMessageEvent):
        event.stop_event()
        yield event.plain_result(
            "Femboy Detector 收藏\n"
            "自动处理群图片/视频和合并聊天记录；私聊处理合并记录。\n"
            "/imgfilter status | model [load] | stats | pending\n"
            "/imgfilter pause | resume\n"
            "/imgfilter test（附带图片/视频）\n"
            "/imgfilter confirm|reject <缓存ID前缀>\n"
            "/imgfilter forward_to <QQ>（off 关闭）自动转发收藏图片\n"
            "审核/导出：AstrBot 管理界面 → 插件 → 可视化视图。"
        )

    def _do_review(self, prefix: str, accept: bool) -> str:
        prefix = prefix.strip()
        if not re.fullmatch(r"[0-9a-fA-F-]{4,36}", prefix):
            return "请输入至少 4 位缓存 ID 前缀。"
        status, row, error = self.pipeline.review(prefix, accept)
        if status == "not_found":
            return f"没有找到缓存图片：{prefix}"
        if status == "ambiguous":
            return "前缀匹配多张，请提供更长 ID。"
        if status == "error":
            return f"审核失败：{error}"
        return f"已{'收藏' if accept else '拒绝'} {row['id']}"


def _is_flash_message(event: AstrMessageEvent) -> bool:
    text = str(getattr(event, "message_str", "") or "")
    raw = getattr(event.message_obj, "raw_message", "")
    try:
        raw_text = raw if isinstance(raw, str) else str(raw)
    except Exception:
        raw_text = ""
    lowered = (text + " " + raw_text).lower()
    return "闪照" in lowered or "flash" in lowered


def _collect_media(event: AstrMessageEvent) -> list[tuple[object, str]]:
    message = getattr(event.message_obj, "message", None) or []
    media: list[tuple[object, str]] = []
    for component in message:
        if isinstance(component, MessageImage):
            media.append((component, "image"))
        elif isinstance(component, MessageVideo):
            media.append((component, "video"))
        elif isinstance(component, Reply):
            for nested in getattr(component, "chain", None) or []:
                if isinstance(nested, MessageImage):
                    media.append((nested, "image"))
                elif isinstance(nested, MessageVideo):
                    media.append((nested, "video"))
    return media


def _has_forward(event: AstrMessageEvent) -> bool:
    message = getattr(event.message_obj, "message", None) or []
    return any(isinstance(component, (Forward, Nodes, Node, Json)) for component in message)


def _looks_like_our_command(text: str) -> bool:
    stripped = (text or "").lstrip()
    for prefix in ("/", "!", "！"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix):].lstrip()
            break
    return stripped.lower().startswith("imgfilter")
