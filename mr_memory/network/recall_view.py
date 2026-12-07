"""Compact, read-only prompt views for group recall."""
from datetime import datetime
import re

from ..agent import _message_tables
from ..content import text_view
from ..prompt_view import learning_material_view
from .base import packed


_SVG = re.compile(r"<svg\b(?:[^>]*?/>|[\s\S]*?(?:</svg\s*>|$))", re.I)
_BYTES = re.compile(r"(?<![\w+/=-])[A-Za-z0-9+/_-]{160,}={0,2}(?![\w+/=-])", re.ASCII)


def prose(value, limit=None):
    text = text_view(value)
    if not isinstance(text, str):
        text = packed(text)
    text = _BYTES.sub("[编码数据]", _SVG.sub("[SVG 图像]", text))
    if limit and len(text) > limit:
        return text[:limit] + "…"
    return text


def media_types(parts):
    kinds = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in ("image", "audio", "record", "video", "file", "nodes", "node"):
            kinds.append(kind)
        elif kind == "reply":
            kinds.extend("quoted_" + k for k in media_types(part.get("content") or []))
    return list(dict.fromkeys(kinds))


def message(row, handles, limit):
    parts = row.get("content") or []
    mid = row.get("id")
    body = row.get("plain_text") or ""
    if not body:
        material = learning_material_view([{"id": mid, "content": parts}])[0]["content"]
        body = " ".join(prose(p.get("text") or p.get("result_preview") or p.get("result"), 320)
                        for p in material if isinstance(p, dict) and p.get("type") in ("text", "tool_result")
                        and (p.get("text") or p.get("result_preview") or p.get("result")))
    name = row.get("sender_name") or ""
    result = dict(id=f"E|message:{mid}" if isinstance(mid, int) else mid,
                  sender_id=handles.get(row.get("sender_id")) or row.get("sender_id"),
                  sender_name=name, role=row.get("role") or "USER", sent_at=row.get("sent_at"),
                  text=prose(body, limit))
    if isinstance(result["sent_at"], int):
        result["sent_at_local"] = datetime.fromtimestamp(result["sent_at"]).astimezone().isoformat(timespec="seconds")
    if kinds := media_types(parts):
        result["media"] = kinds
    return result


def transcript(rows):
    return _message_tables(rows)
