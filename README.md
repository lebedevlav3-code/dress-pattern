# Atelier CAD (dress-pattern)

Параметрический конструктор выкроек для 3S Atelier.

**Контракт:** мерки + описание → `PatternSpec` (OpenRouter) → parametric drafting (ЕМКО/Мюллер) → PDF A4 / SVG / DXF.  
LLM **не** рисует крой.

## Документация

- **Пользователь:** [`docs/USER-GUIDE.md`](docs/USER-GUIDE.md) — как пользоваться, рекомендации, типичные ошибки
- **Печать 1:1:** [`docs/PRINT-A4.md`](docs/PRINT-A4.md)
- Агент: [`docs/ai/CONTEXT.md`](docs/ai/CONTEXT.md) · [`docs/ai/BACKLOG.md`](docs/ai/BACKLOG.md) · [`docs/ai/JOURNAL.md`](docs/ai/JOURNAL.md)

## Быстрый старт

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # опционально: ключ можно вставить в сайдбаре UI
streamlit run app.py
```

В сайдбаре Streamlit: поле **OPENROUTER_API_KEY** → «Проверить ключ» / «Принять ключ» —
сразу сообщение «принят» или «отклонён». Можно сохранить в локальный `.env`.

Smoke без UI:

```bash
python scripts/smoke_pattern.py
```
