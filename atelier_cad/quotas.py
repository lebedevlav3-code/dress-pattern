"""OpenRouter daily quotas (local file counter, no PII)."""

from __future__ import annotations

import json
import os
from datetime import date, timezone, datetime
from pathlib import Path
from typing import Any

from atelier_cad.llm_log import log_llm_event

DEFAULT_DAILY_LIMIT = 40
QUOTA_PATH = Path("outputs/openrouter_quota.json")


class QuotaExceeded(RuntimeError):
    """Raised when local daily OpenRouter call budget is exhausted."""


def daily_limit() -> int:
    raw = os.getenv("OPENROUTER_DAILY_QUOTA", str(DEFAULT_DAILY_LIMIT))
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_DAILY_LIMIT


def _today() -> str:
    return date.today().isoformat()


def _load(path: Path = QUOTA_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"day": _today(), "count": 0}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"day": _today(), "count": 0}
        if data.get("day") != _today():
            return {"day": _today(), "count": 0}
        return {"day": _today(), "count": int(data.get("count", 0))}
    except (OSError, ValueError, TypeError):
        return {"day": _today(), "count": 0}


def _save(data: dict[str, Any], path: Path = QUOTA_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def quota_status(path: Path = QUOTA_PATH) -> dict[str, Any]:
    data = _load(path)
    limit = daily_limit()
    used = int(data["count"])
    return {
        "day": data["day"],
        "used": used,
        "limit": limit,
        "remaining": max(0, limit - used) if limit > 0 else None,
    }


def consume_quota_or_raise(path: Path = QUOTA_PATH) -> dict[str, Any]:
    """
    Increment local counter. limit=0 disables the cap.
    """
    limit = daily_limit()
    data = _load(path)
    used = int(data["count"])
    if limit > 0 and used >= limit:
        log_llm_event(
            event="openrouter_quota_exceeded",
            ok=False,
            error_class="QuotaExceeded",
            extra={"used": used, "limit": limit},
        )
        raise QuotaExceeded(
            f"Дневная квота OpenRouter исчерпана ({used}/{limit}). "
            "Завтра снова или поднимите OPENROUTER_DAILY_QUOTA."
        )
    data["count"] = used + 1
    data["day"] = _today()
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    _save(data, path)
    status = quota_status(path)
    log_llm_event(
        event="openrouter_quota_consume",
        ok=True,
        extra={"used": status["used"], "limit": status["limit"]},
    )
    return status
