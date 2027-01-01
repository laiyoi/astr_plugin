"""Forward saved media to a QQ user over the current OneBot v11 channel.

AstrBot's official proactive API (``Context.send_message``) is the primary
path.  Its aiocqhttp implementation, however, calls the OneBot API without a
``self_id``.  aiocqhttp can only resolve that call when the bot instance has
exactly one reverse-WebSocket API client; with several QQ accounts connected
(or none) it raises ``ApiNotAvailable``.  When this module can verify a
concrete, connected ``self_id`` on a bot instance, it therefore falls back to
``send_private_msg`` on that same instance and passes ``self_id`` explicitly.
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astrbot.api.event import MessageChain
from astrbot.api.message_components import Image as MessageImage
from astrbot.api.message_components import Video as MessageVideo
from astrbot.api.platform import MessageType

try:  # aiocqhttp ships with AstrBot's OneBot v11 adapter
    from aiocqhttp.exceptions import ActionFailed, ApiNotAvailable, NetworkError
except Exception:  # pragma: no cover - keeps the plugin importable without it

    class ApiNotAvailable(Exception):
        """Placeholder used when aiocqhttp is not installed."""

    class ActionFailed(Exception):
        """Placeholder used when aiocqhttp is not installed."""

    class NetworkError(Exception):
        """Placeholder used when aiocqhttp is not installed."""


SEND_TIMEOUT_SEC = 60
_HINT_LIMIT = 512


@dataclass(frozen=True)
class OneBotEndpoint:
    """A concrete OneBot (aiocqhttp) bot instance and its routing state."""

    platform_id: str
    bot: Any
    self_id: str = ""
    connected: bool | None = None
    """True/False when probed from the client, None when it cannot be probed."""
    single_connection: bool = False
    """True when the bot instance has exactly one reverse-WS API client."""

    def label(self) -> str:
        bot = "无客户端" if self.bot is None else (
            f"bot {mask_id(self.self_id)}" if self.self_id else "bot 未指定"
        )
        if self.bot is None:
            state = ""
        elif self.connected is True:
            state = "已连接"
        elif self.connected is False:
            state = "未连接"
        else:
            state = "状态未知"
        suffix = f",{state}" if state else ""
        return f"{self.platform_id or '?'}({bot}{suffix})"


@dataclass(frozen=True)
class RouteResolution:
    endpoint: OneBotEndpoint | None = None
    reason: str = ""
    detail: str = ""
    candidates: tuple[str, ...] = ()


@dataclass(frozen=True)
class SendResult:
    ok: bool
    reason: str = ""
    via: str = ""
    platform_id: str = ""
    self_id: str = ""
    detail: str = ""


def mask_id(value: Any) -> str:
    """Mask a QQ number for logs while keeping it recognisable."""
    text = str(value or "")
    if not text:
        return "-"
    if len(text) <= 4:
        return "*" * len(text)
    if len(text) <= 8:
        return f"{text[:1]}***{text[-1:]}"
    return f"{text[:3]}****{text[-3:]}"


def _meta_of(platform: Any) -> Any:
    meta = getattr(platform, "meta", None)
    if callable(meta):
        try:
            meta = meta()
        except Exception:  # noqa: BLE001 - foreign platform implementation
            return None
    return meta


def _bot_of(platform: Any) -> Any:
    getter = getattr(platform, "get_client", None)
    if callable(getter):
        try:
            bot = getter()
        except Exception:  # noqa: BLE001 - foreign platform implementation
            bot = None
        if bot is not None:
            return bot
    return getattr(platform, "bot", None)


def _http_api_available(bot: Any) -> bool:
    http_api = getattr(getattr(bot, "_api", None), "_http_api", None)
    return bool(getattr(http_api, "_api_root", None))


def discover_endpoints(context: Any) -> list[OneBotEndpoint]:
    """List the OneBot v11 bot instances known to AstrBot.

    One endpoint per connected ``self_id``; a disconnected or unprobeable bot
    yields a single placeholder so callers can tell offline from absent.
    """
    endpoints: list[OneBotEndpoint] = []
    manager = getattr(context, "platform_manager", None)
    for platform in getattr(manager, "platform_insts", None) or []:
        meta = _meta_of(platform)
        if getattr(meta, "name", "") != "aiocqhttp":
            continue
        platform_id = str(getattr(meta, "id", "") or "")
        bot = _bot_of(platform)
        if bot is None or not callable(getattr(bot, "call_action", None)):
            endpoints.append(OneBotEndpoint(platform_id=platform_id, bot=None, connected=False))
            continue

        clients = getattr(bot, "_wsr_api_clients", None)
        if not isinstance(clients, dict):
            connected = True if _http_api_available(bot) else None
            endpoints.append(
                OneBotEndpoint(
                    platform_id=platform_id,
                    bot=bot,
                    connected=connected,
                    single_connection=connected is True,
                )
            )
            continue

        keys = [str(key) for key in clients.keys() if str(key)]
        concrete = sorted({key for key in keys if key != "*"})
        single = len(keys) == 1
        if concrete:
            for self_id in concrete:
                endpoints.append(
                    OneBotEndpoint(
                        platform_id=platform_id,
                        bot=bot,
                        self_id=self_id,
                        connected=True,
                        single_connection=single,
                    )
                )
        elif "*" in keys:
            # A wildcard connection cannot be selected with self_id, but the
            # official no-self_id call still works while it is the only one.
            endpoints.append(
                OneBotEndpoint(
                    platform_id=platform_id,
                    bot=bot,
                    connected=True,
                    single_connection=single,
                )
            )
        elif _http_api_available(bot):
            endpoints.append(
                OneBotEndpoint(
                    platform_id=platform_id,
                    bot=bot,
                    connected=True,
                    single_connection=True,
                )
            )
        else:
            endpoints.append(OneBotEndpoint(platform_id=platform_id, bot=bot, connected=False))
    return endpoints


def resolve_route(
    context: Any,
    *,
    platform_id: str = "",
    self_id: str = "",
    hint: tuple[str, str] | None = None,
) -> RouteResolution:
    """Pick the bot instance that should send a private message.

    ``platform_id``/``self_id`` are explicit preferences (plugin config or a
    route persisted by ``/imgfilter forward_to``) and are treated strictly:
    if they are stale we refuse instead of silently using another QQ.
    ``hint`` is a best-effort route learned from the target's recent messages.
    """
    endpoints = discover_endpoints(context)
    labels = tuple(endpoint.label() for endpoint in endpoints)
    if not endpoints:
        return RouteResolution(reason="no_platform")
    if all(endpoint.bot is None for endpoint in endpoints):
        return RouteResolution(reason="no_bot", candidates=labels)

    platform_id = str(platform_id or "").strip()
    self_id = str(self_id or "").strip()
    if platform_id:
        endpoints = [endpoint for endpoint in endpoints if endpoint.platform_id == platform_id]
        if not endpoints:
            return RouteResolution(
                reason="platform_missing",
                detail=f"platform_id={platform_id}",
                candidates=labels,
            )
    if self_id:
        endpoints = [endpoint for endpoint in endpoints if endpoint.self_id == self_id]
        if not endpoints:
            return RouteResolution(
                reason="self_id_missing",
                detail=f"self_id={mask_id(self_id)}",
                candidates=labels,
            )
        if len(endpoints) > 1:
            return RouteResolution(
                reason="ambiguous",
                detail="同一个机器人同时连接了多个平台实例",
                candidates=tuple(endpoint.label() for endpoint in endpoints),
            )
        endpoint = endpoints[0]
        if endpoint.connected is False:
            return RouteResolution(
                reason="offline",
                detail=f"self_id={mask_id(self_id)}",
                candidates=labels,
            )
        return RouteResolution(endpoint=endpoint)

    usable = [endpoint for endpoint in endpoints if endpoint.connected is not False]
    if not usable:
        return RouteResolution(reason="offline", candidates=labels)
    if hint:
        hint_platform, hint_self = (str(item or "") for item in hint)
        for endpoint in usable:
            if endpoint.platform_id == hint_platform and endpoint.self_id == hint_self:
                return RouteResolution(endpoint=endpoint)
    if len(usable) == 1:
        return RouteResolution(endpoint=usable[0])
    return RouteResolution(
        reason="ambiguous",
        candidates=tuple(endpoint.label() for endpoint in usable),
    )


def remember_route(store: dict[str, tuple[str, str]], sender_id: str, platform_id: str, self_id: str) -> None:
    """Remember the bot route a user recently talked to (bounded LRU-ish map)."""
    sender_id = str(sender_id or "").strip()
    platform_id = str(platform_id or "").strip()
    self_id = str(self_id or "").strip()
    if not sender_id or not platform_id or not self_id:
        return
    store.pop(sender_id, None)
    store[sender_id] = (platform_id, self_id)
    while len(store) > _HINT_LIMIT:
        store.pop(next(iter(store)), None)


def _umo(platform_id: str, target: str) -> str:
    return f"{platform_id}:{MessageType.FRIEND_MESSAGE.value}:{target}"


def _build_chain(path: Path, is_video: bool) -> MessageChain:
    component = (
        MessageVideo.fromFileSystem(str(path))
        if is_video
        else MessageImage.fromFileSystem(str(path))
    )
    return MessageChain([component])


async def _build_onebot_segments(path: Path, is_video: bool) -> list[dict]:
    if is_video:
        return [{"type": "video", "data": {"file": path.resolve().as_uri()}}]
    raw = await asyncio.to_thread(path.read_bytes)
    encoded = base64.b64encode(raw).decode("ascii")
    return [{"type": "image", "data": {"file": f"base64://{encoded}"}}]


def _action_detail(exc: Any) -> str:
    result = getattr(exc, "result", None)
    if isinstance(result, dict):
        retcode = result.get("retcode")
        message = result.get("message") or result.get("wording") or result.get("msg") or ""
        parts = []
        if retcode is not None:
            parts.append(f"retcode={retcode}")
        if message:
            parts.append(f"message={message}")
        if parts:
            return " ".join(parts)
    retcode = getattr(exc, "retcode", None)
    return f"retcode={retcode}" if retcode is not None else ""


def _qq_number(value: str) -> int | None:
    text = str(value or "").strip()
    if not text.isdigit() or not (5 <= len(text) <= 20):
        return None
    return int(text)


def _as_param_id(value: str) -> int | str:
    text = str(value or "").strip()
    return int(text) if text.isdigit() else text


async def send_private_media(
    context: Any,
    endpoint: OneBotEndpoint,
    target: str,
    path: str | Path,
    media_type: str = "image",
) -> SendResult:
    """Send one saved file as a private message; never raises on send failure."""
    user_id = _qq_number(target)
    if user_id is None:
        return SendResult(False, "invalid_target", detail="target is not a valid QQ number")
    if endpoint.bot is None:
        return SendResult(False, "no_bot", platform_id=endpoint.platform_id)

    media_path = Path(path)
    if not media_path.is_file():
        return SendResult(
            False, "file_missing", detail=media_path.name,
            platform_id=endpoint.platform_id, self_id=endpoint.self_id,
        )
    is_video = str(media_type or "") == "video"

    official_viable = endpoint.connected is not False and (
        not endpoint.self_id or endpoint.single_connection
    )
    explicit_viable = bool(endpoint.self_id) and endpoint.connected is True
    official_error: SendResult | None = None

    if official_viable:
        result = await _send_official(context, endpoint, str(user_id), media_path, is_video)
        if result.ok:
            return result
        official_error = result
        if not (explicit_viable and result.reason in {"api_unavailable", "platform_missing"}):
            return result
    elif not explicit_viable:
        return SendResult(
            False,
            "api_unavailable",
            detail="没有可确认的 OneBot API 通道",
            platform_id=endpoint.platform_id,
            self_id=endpoint.self_id,
        )

    result = await _send_explicit(endpoint, user_id, media_path, is_video)
    if official_error is not None and not result.ok:
        result = SendResult(
            result.ok,
            result.reason,
            result.via,
            result.platform_id,
            result.self_id,
            f"官方接口失败({official_error.reason})；OneBot 接口失败({result.detail})",
        )
    return result


async def _send_official(
    context: Any,
    endpoint: OneBotEndpoint,
    target: str,
    path: Path,
    is_video: bool,
) -> SendResult:
    platform_id = endpoint.platform_id
    self_id = endpoint.self_id
    if not platform_id:
        return SendResult(False, "platform_missing", via="official")
    try:
        sent = await asyncio.wait_for(
            context.send_message(_umo(platform_id, target), _build_chain(path, is_video)),
            timeout=SEND_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError:
        return SendResult(False, "timeout", "official", platform_id, self_id, "主动发送超时")
    except ApiNotAvailable as exc:
        return SendResult(
            False, "api_unavailable", "official", platform_id, self_id, str(exc) or "OneBot API 不可用"
        )
    except ActionFailed as exc:
        return SendResult(
            False, "action_failed", "official", platform_id, self_id, _action_detail(exc)
        )
    except NetworkError as exc:
        return SendResult(False, "network", "official", platform_id, self_id, str(exc))
    except Exception as exc:  # noqa: BLE001 - forwarder must not break collection
        return SendResult(
            False, "error", "official", platform_id, self_id, f"{type(exc).__name__}: {exc}"
        )
    if not sent:
        return SendResult(
            False,
            "platform_missing",
            "official",
            platform_id,
            self_id,
            f"platform_id={platform_id}",
        )
    return SendResult(True, "ok", "official", platform_id, self_id)


async def _send_explicit(
    endpoint: OneBotEndpoint,
    user_id: int,
    path: Path,
    is_video: bool,
) -> SendResult:
    platform_id = endpoint.platform_id
    self_id = endpoint.self_id
    try:
        segments = await _build_onebot_segments(path, is_video)
    except OSError as exc:
        return SendResult(False, "file_missing", "onebot", platform_id, self_id, str(exc))

    params: dict[str, Any] = {"user_id": user_id, "message": segments}
    if self_id:
        params["self_id"] = _as_param_id(self_id)
    try:
        await asyncio.wait_for(
            endpoint.bot.call_action("send_private_msg", **params),
            timeout=SEND_TIMEOUT_SEC,
        )
    except asyncio.TimeoutError:
        return SendResult(False, "timeout", "onebot", platform_id, self_id, "send_private_msg 超时")
    except ApiNotAvailable as exc:
        return SendResult(
            False, "api_unavailable", "onebot", platform_id, self_id, str(exc) or "OneBot API 不可用"
        )
    except ActionFailed as exc:
        return SendResult(
            False, "action_failed", "onebot", platform_id, self_id, _action_detail(exc)
        )
    except NetworkError as exc:
        return SendResult(False, "network", "onebot", platform_id, self_id, str(exc))
    except Exception as exc:  # noqa: BLE001 - forwarder must not break collection
        return SendResult(
            False,
            "error",
            "onebot",
            platform_id,
            self_id,
            f"{type(exc).__name__}: {exc}",
        )
    return SendResult(True, "ok", "onebot", platform_id, self_id)
