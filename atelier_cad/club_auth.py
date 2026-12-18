"""Проверка входа в CAD через API клуба (email/пароль администратора)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


DEFAULT_LOGIN_URL = "https://club.lebedevaprof.ru/api/v1/cad/login"


def club_login_url() -> str:
    return os.getenv("CLUB_CAD_LOGIN_URL", DEFAULT_LOGIN_URL).strip() or DEFAULT_LOGIN_URL


def require_club_auth() -> bool:
    """На hosted CAD вход обязателен; локально — по флагу."""
    hosted = os.getenv("ATELIER_CAD_HOSTED", "").strip().lower() in ("1", "true", "yes")
    forced = os.getenv("ATELIER_CAD_REQUIRE_CLUB_AUTH", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    return hosted or forced


def verify_club_admin(email: str, password: str, *, timeout_sec: float = 12.0) -> dict[str, Any]:
    """
    POST email/password → club API.
    Returns {ok: True, email, fullName} or {ok: False, error}.
    """
    email = (email or "").strip().lower()
    if not email or not password:
        return {"ok": False, "error": "empty_credentials"}

    body = json.dumps({"email": email, "password": password}).encode("utf-8")
    req = urllib.request.Request(
        club_login_url(),
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw) if raw else {}
            if resp.status == 200 and data.get("ok") is True:
                return {
                    "ok": True,
                    "email": data.get("email") or email,
                    "fullName": data.get("fullName"),
                }
            return {"ok": False, "error": data.get("error") or "unauthorized"}
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
            err = payload.get("error") or f"http_{exc.code}"
        except Exception:  # noqa: BLE001
            err = f"http_{exc.code}"
        return {"ok": False, "error": err}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"network:{exc.__class__.__name__}"}
