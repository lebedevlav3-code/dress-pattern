"""OpenRouter client (OpenAI-compatible) for PatternSpec structured output."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from atelier_cad.llm_log import log_llm_event
from atelier_cad.pattern_spec import PatternSpec, PatternSpecError, parse_pattern_spec

DEFAULT_MODEL = "openai/gpt-4o-mini"
DEFAULT_VISION_MODEL = "openai/gpt-4o-mini"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEY_URL = f"{OPENROUTER_BASE_URL}/key"
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
MAX_VISION_IMAGES = 3
MAX_VISION_BYTES = 4 * 1024 * 1024  # 4 MiB per image

# Session / UI override (не пишется в логи). Env остаётся fallback.
_runtime_api_key: str | None = None

_KEY_RE = re.compile(r"^sk-or-v1-[A-Za-z0-9_-]{20,}$")


class OpenRouterNotConfigured(RuntimeError):
    """Raised when OPENROUTER_API_KEY is missing."""


class OpenRouterKeyRejected(ValueError):
    """Raised when a candidate API key fails live validation."""


def _load_system_prompt() -> str:
    path = PROMPTS_DIR / "pattern_spec_system.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return (
        "Ты помогаешь заполнить PatternSpec (JSON параметров швейной модели). "
        "Не рисуй SVG/выкройку. Только параметры."
    )


def _load_vision_prompt() -> str:
    path = PROMPTS_DIR / "pattern_spec_vision.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return _load_system_prompt() + "\nАнализируй фото изделия без мерок и лиц."


def set_runtime_api_key(api_key: str | None) -> None:
    """Override key for this process (UI paste). Pass None to clear override only."""
    global _runtime_api_key
    cleaned = (api_key or "").strip() or None
    _runtime_api_key = cleaned
    if cleaned:
        os.environ["OPENROUTER_API_KEY"] = cleaned


def get_api_key() -> str | None:
    if _runtime_api_key:
        return _runtime_api_key
    return (os.getenv("OPENROUTER_API_KEY") or "").strip() or None


def is_configured() -> bool:
    return bool(get_api_key())


def looks_like_openrouter_key(api_key: str) -> bool:
    return bool(_KEY_RE.match((api_key or "").strip()))


def validate_api_key(api_key: str, *, timeout_sec: float = 12.0) -> tuple[bool, str]:
    """
    Live-проверка ключа через GET /api/v1/key.
    Возвращает (accepted, сообщение_для_UI) — без самого ключа в тексте.
    """
    key = (api_key or "").strip()
    if not key:
        return False, "Ключ пустой — вставьте OPENROUTER_API_KEY."
    if not looks_like_openrouter_key(key):
        return (
            False,
            "Формат ключа не похож на OpenRouter (ожидается sk-or-v1-…). Ключ отклонён.",
        )

    req = urllib.request.Request(
        OPENROUTER_KEY_URL,
        method="GET",
        headers={
            "Authorization": f"Bearer {key}",
            "HTTP-Referer": "https://github.com/lebedevlav3-code/dress-pattern",
            "X-Title": "Atelier CAD",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            data = json.loads(body) if body else {}
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:  # noqa: BLE001
            detail = ""
        if exc.code in (401, 403):
            msg = "Ключ не принят OpenRouter (отклонён / нет доступа)."
            if "security policy" in detail.lower():
                msg = (
                    "Ключ отклонён политикой безопасности OpenRouter "
                    "(проверьте кредиты и settings → privacy/policy в кабинете)."
                )
            log_llm_event(
                event="openrouter_key_validate",
                ok=False,
                error_class=f"HTTP{exc.code}",
            )
            return False, msg
        log_llm_event(
            event="openrouter_key_validate",
            ok=False,
            error_class=f"HTTP{exc.code}",
        )
        return False, f"OpenRouter ответил ошибкой HTTP {exc.code}. Ключ не подтверждён."
    except urllib.error.URLError as exc:
        log_llm_event(
            event="openrouter_key_validate",
            ok=False,
            error_class=type(exc).__name__,
        )
        return False, f"Нет связи с OpenRouter: {exc.reason}. Ключ не проверен."
    except Exception as exc:  # noqa: BLE001
        log_llm_event(
            event="openrouter_key_validate",
            ok=False,
            error_class=type(exc).__name__,
        )
        return False, f"Не удалось проверить ключ: {type(exc).__name__}."

    # Successful auth — optional usage hints (без секретов)
    label = ""
    if isinstance(data, dict):
        inner = data.get("data") if isinstance(data.get("data"), dict) else data
        if isinstance(inner, dict):
            limit = inner.get("limit")
            usage = inner.get("usage")
            if limit is not None or usage is not None:
                label = f" (usage={usage}, limit={limit})"

    log_llm_event(event="openrouter_key_validate", ok=True)
    return True, f"Ключ принят OpenRouter.{label}"


def accept_api_key(
    api_key: str,
    *,
    persist_env: bool = False,
    env_path: Path | None = None,
) -> str:
    """
    Validate → set runtime key. Optionally upsert OPENROUTER_API_KEY in local .env.
    Returns success message or raises OpenRouterKeyRejected.
    """
    ok, message = validate_api_key(api_key)
    if not ok:
        raise OpenRouterKeyRejected(message)
    set_runtime_api_key(api_key.strip())
    if persist_env:
        path = env_path or Path(".env")
        _upsert_env_key(path, "OPENROUTER_API_KEY", api_key.strip())
        message = f"{message} Сохранён в {path.name} (не коммитить)."
    return message


def _upsert_env_key(path: Path, name: str, value: str) -> None:
    """Write or replace KEY=value in a local .env file. Never log value."""
    lines: list[str] = []
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    found = False
    prefix = f"{name}="
    for line in lines:
        if line.startswith(prefix) or line.startswith(f"export {prefix}"):
            out.append(f"{name}={value}")
            found = True
        else:
            out.append(line)
    if not found:
        if out and out[-1].strip():
            out.append("")
        out.append(f"{name}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def pattern_spec_json_schema() -> dict[str, Any]:
    """JSON Schema for OpenRouter structured outputs."""
    return PatternSpec.model_json_schema()


def text_to_pattern_spec(
    description: str,
    *,
    model: str | None = None,
    temperature: float = 0.2,
) -> PatternSpec:
    """
    Call OpenRouter to fill PatternSpec from a Russian garment description.
    Does NOT send body measurements (PII). Measurements are applied later in CAD.
    """
    from atelier_cad.quotas import consume_quota_or_raise

    api_key = get_api_key()
    if not api_key:
        raise OpenRouterNotConfigured(
            "OPENROUTER_API_KEY не задан. Используйте ручной PatternSpec или пресет."
        )

    consume_quota_or_raise()

    model_id = model or os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    system = _load_system_prompt()
    user = (
        "Описание изделия от ученицы (без мерок):\n"
        f"{description.strip()}\n\n"
        "Верни только объект PatternSpec по схеме."
    )

    log_llm_event(
        event="pattern_spec_request",
        model=model_id,
        prompt_chars=len(system) + len(user),
    )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Пакет openai не установлен") from exc

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
    schema = pattern_spec_json_schema()

    try:
        completion = client.chat.completions.create(
            model=model_id,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "pattern_spec",
                    "strict": True,
                    "schema": _make_schema_strict(schema),
                },
            },
            extra_headers={
                "HTTP-Referer": "https://github.com/lebedevlav3-code/dress-pattern",
                "X-Title": "Atelier CAD",
            },
        )
        content = completion.choices[0].message.content or ""
        log_llm_event(
            event="pattern_spec_response",
            model=model_id,
            response_chars=len(content),
            ok=True,
        )
        data = json.loads(content)
        data["source"] = "openrouter"
        return parse_pattern_spec(data)
    except PatternSpecError:
        log_llm_event(
            event="pattern_spec_invalid",
            model=model_id,
            ok=False,
            error_class="PatternSpecError",
        )
        raise
    except Exception as exc:  # noqa: BLE001 — surface as PatternSpecError to UI
        log_llm_event(
            event="pattern_spec_error",
            model=model_id,
            ok=False,
            error_class=type(exc).__name__,
        )
        raise PatternSpecError(f"OpenRouter не смог построить PatternSpec: {exc}") from exc


def _image_to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    import base64

    if len(image_bytes) > MAX_VISION_BYTES:
        raise PatternSpecError(
            f"Фото слишком большое (>{MAX_VISION_BYTES // (1024 * 1024)} МБ). Сожмите файл."
        )
    if not image_bytes:
        raise PatternSpecError("Пустой файл изображения.")
    b64 = base64.standard_b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _guess_image_mime(filename: str | None, raw: bytes) -> str:
    name = (filename or "").lower()
    if name.endswith(".png") or raw[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if name.endswith(".webp") or raw[:4] == b"RIFF":
        return "image/webp"
    return "image/jpeg"


def vision_to_pattern_spec(
    images: list[tuple[bytes, str | None]],
    *,
    hint: str = "",
    model: str | None = None,
    temperature: float = 0.2,
) -> PatternSpec:
    """
    1–3 фото → PatternSpec (editable). Без мерок и без лиц в промпте.
    images: list of (bytes, optional filename).
    """
    from atelier_cad.quotas import consume_quota_or_raise

    api_key = get_api_key()
    if not api_key:
        raise OpenRouterNotConfigured(
            "OPENROUTER_API_KEY не задан. Vision недоступен без ключа."
        )
    if not images:
        raise PatternSpecError("Загрузите хотя бы одно фото (до 3).")
    if len(images) > MAX_VISION_IMAGES:
        raise PatternSpecError(f"Максимум {MAX_VISION_IMAGES} фото.")

    consume_quota_or_raise()

    model_id = (
        model
        or os.getenv("OPENROUTER_VISION_MODEL")
        or os.getenv("OPENROUTER_MODEL")
        or DEFAULT_VISION_MODEL
    )
    system = _load_vision_prompt()
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Фото референса изделия (без мерок). "
                "Верни только объект PatternSpec по схеме."
                + (f"\nПодсказка ученицы: {hint.strip()}" if hint.strip() else "")
            ),
        }
    ]
    for raw, filename in images:
        mime = _guess_image_mime(filename, raw)
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_to_data_url(raw, mime)},
            }
        )

    log_llm_event(
        event="pattern_spec_vision_request",
        model=model_id,
        prompt_chars=len(system) + len(hint),
        extra={"images": len(images)},
    )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Пакет openai не установлен") from exc

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
    schema = pattern_spec_json_schema()

    try:
        completion = client.chat.completions.create(
            model=model_id,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "pattern_spec",
                    "strict": True,
                    "schema": _make_schema_strict(schema),
                },
            },
            extra_headers={
                "HTTP-Referer": "https://github.com/lebedevlav3-code/dress-pattern",
                "X-Title": "Atelier CAD",
            },
        )
        body = completion.choices[0].message.content or ""
        log_llm_event(
            event="pattern_spec_vision_response",
            model=model_id,
            response_chars=len(body),
            ok=True,
        )
        data = json.loads(body)
        data["source"] = "vision"
        return parse_pattern_spec(data)
    except PatternSpecError:
        log_llm_event(
            event="pattern_spec_vision_invalid",
            model=model_id,
            ok=False,
            error_class="PatternSpecError",
        )
        raise
    except Exception as exc:  # noqa: BLE001
        log_llm_event(
            event="pattern_spec_vision_error",
            model=model_id,
            ok=False,
            error_class=type(exc).__name__,
        )
        raise PatternSpecError(f"Vision не смог построить PatternSpec: {exc}") from exc


def _make_schema_strict(schema: dict[str, Any]) -> dict[str, Any]:
    """
    OpenAI-style strict JSON schema needs additionalProperties:false on objects.
    Pydantic schemas are close; we shallow-fix common gaps.
    """
    out = json.loads(json.dumps(schema))

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                node.setdefault("additionalProperties", False)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(out)
    return out


def describe_to_spec_or_preset(description: str) -> PatternSpec:
    """
    Prefer OpenRouter; if key missing, heuristic map for smoke / offline demo.
    """
    if is_configured():
        return text_to_pattern_spec(description)

    from atelier_cad.pattern_spec import (
        LengthPreset,
        preset_dress_sheath_boat_midi,
        preset_dress_sheath_with_sleeve,
        preset_skirt_a_line,
        preset_skirt_straight,
        preset_sleeve_set_in_long,
        preset_t_shirt,
    )

    low = description.lower()
    log_llm_event(event="pattern_spec_offline_heuristic", ok=True, extra={"chars": len(description)})
    if "футболк" in low or "t-shirt" in low or "tshirt" in low:
        return preset_t_shirt()
    if "рукав" in low and "футляр" not in low and "плать" not in low:
        return preset_sleeve_set_in_long()
    if ("футляр" in low or "плать" in low) and "рукав" in low:
        return preset_dress_sheath_with_sleeve()
    if "футляр" in low or "плать" in low:
        return preset_dress_sheath_boat_midi()
    if "трапец" in low or "a-line" in low or "а-силуэт" in low:
        if "макс" in low:
            return preset_skirt_a_line(length=LengthPreset.MAXI)
        if "мини" in low:
            return preset_skirt_a_line(length=LengthPreset.MINI)
        return preset_skirt_a_line()
    if "юбк" in low and "макс" in low:
        return preset_skirt_straight(length=LengthPreset.MAXI)
    if "юбк" in low and "мини" in low:
        return preset_skirt_straight(length=LengthPreset.MINI)
    return preset_skirt_straight()
