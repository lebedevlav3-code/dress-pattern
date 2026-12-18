"""Руководство пользователя Atelier CAD — загрузка для Streamlit UI."""

from __future__ import annotations

from pathlib import Path

_FALLBACK = """
# Atelier CAD — краткая справка

Полный файл руководства не найден в образе. Обновите деплой с `docs/USER-GUIDE.md`.

1. Мерки в сайдбаре (см) → модель из списка → «Применить модель».
2. PDF A4 → печать **Actual size / 100%** → квадрат 5×5 см = 50 мм.
3. Склейка → контрольные мерки → **макет** (±1–1.5 см) → правки → основная ткань.
4. AI предлагает параметры, не рисует крой. Посадка без макета не обещается.
"""


def load_user_guide_md() -> str:
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "docs" / "USER-GUIDE.md",
        Path("/app/docs/USER-GUIDE.md"),
    ]
    for path in candidates:
        try:
            if path.is_file():
                return path.read_text(encoding="utf-8")
        except OSError:
            continue
    return _FALLBACK.strip()
