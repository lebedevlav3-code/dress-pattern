"""Atelier CAD — Streamlit UI (тонкая оболочка над atelier_cad)."""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from atelier_cad.club_auth import require_club_auth, verify_club_admin
from atelier_cad.export import export_all
from atelier_cad.measurements import DEFAULT_MEASUREMENTS, FigureOptions, Measurements
from atelier_cad.models import build_from_spec
from atelier_cad.openrouter import (
    OpenRouterKeyRejected,
    OpenRouterNotConfigured,
    accept_api_key,
    describe_to_spec_or_preset,
    is_configured,
    validate_api_key,
    vision_to_pattern_spec,
)
from atelier_cad.pattern_spec import (
    PatternSpec,
    PatternSpecError,
    DEFAULT_MODEL_PRESET_LABEL,
    MODEL_PRESET_CATALOG,
    build_preset_by_label,
    parse_pattern_spec,
    preset_skirt_straight,
    suggested_di_cm,
)
from atelier_cad.print_guide import PRINT_SCALE_GUIDE_MD
from atelier_cad.quotas import QuotaExceeded, quota_status
from atelier_cad.spec_checks import check_pattern_spec
from atelier_cad.user_guide import load_user_guide_md

load_dotenv()

HOSTED = os.getenv("ATELIER_CAD_HOSTED", "").strip().lower() in ("1", "true", "yes")
CURATOR_URL = os.getenv(
    "CLUB_CURATOR_URL",
    "https://club.lebedevaprof.ru/account",
).strip()

st.set_page_config(page_title="Atelier CAD", layout="wide")


def _gate_club_login() -> None:
    """На hosted — вход email/паролем администратора клуба (тот же, что /login)."""
    if not require_club_auth():
        return
    if st.session_state.get("club_auth_ok"):
        with st.sidebar:
            who = st.session_state.get("club_auth_email") or "admin"
            st.caption(f"Вошли как {who}")
            if st.button("Выйти"):
                for key in ("club_auth_ok", "club_auth_email", "club_auth_name"):
                    st.session_state.pop(key, None)
                st.rerun()
        return

    st.title("Вход в Atelier CAD")
    st.caption(
        "Тот же email и пароль, что у администратора клуба "
        "(club.lebedevaprof.ru). Доступ только для is_admin."
    )
    with st.form("club_login"):
        email = st.text_input("Email")
        password = st.text_input("Пароль", type="password")
        submitted = st.form_submit_button("Войти", type="primary")
    if submitted:
        result = verify_club_admin(email, password)
        if result.get("ok"):
            st.session_state.club_auth_ok = True
            st.session_state.club_auth_email = result.get("email") or email
            st.session_state.club_auth_name = result.get("fullName")
            st.rerun()
        err = result.get("error") or "unauthorized"
        if err == "forbidden":
            st.error("Этот аккаунт не администратор клуба.")
        elif err == "unauthorized":
            st.error("Неверный email или пароль.")
        else:
            st.error(f"Не удалось войти ({err}). Проверьте связь с API клуба.")
    st.stop()


_gate_club_login()

st.title("Atelier CAD — параметрический конструктор")
st.caption(
    "Ядро: мерки → PatternSpec → parametric drafting → PDF/SVG/DXF. "
    "AI не рисует крой, только предлагает параметры. "
    "Посадка без макета не обещается."
)

with st.expander("Для кого и когда использовать", expanded=False):
    st.markdown(
        """
**Для кого:** ателье / MTM / владелец — индивидуальный крой под клиента, PDF и DXF.

**Когда:** нужен параметрический чертёж по методике (ЕМКО/Мюллер), не раздача ученицам на сайте клуба.

**Когда лучше Pattern Studio клуба:** урок МК, у учениц разные фигуры, модель уже в каталоге FreeSewing
(или идёт через Brief → новый design). Studio — LMS «мерки в ЛК → PDF к уроку»; CAD туда не встраиваем.

Два продукта, не сливать (мосты только мерки · Brief · CTA).

Подробно: вкладка **«Справка»** или файл `docs/USER-GUIDE.md`.
"""
    )


def _qp_float(name: str) -> float | None:
    raw = st.query_params.get(name)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _flush_pending_widget_values() -> None:
    """Применить отложенные значения виджетов ДО их создания (Streamlit rule)."""
    pending = st.session_state.pop("_pending_widget_values", None)
    if not pending:
        return
    for key, val in pending.items():
        st.session_state[key] = val


def _queue_widget_value(key: str, value: float) -> None:
    pending = dict(st.session_state.get("_pending_widget_values") or {})
    pending[key] = value
    st.session_state["_pending_widget_values"] = pending


def _init_session() -> None:
    _flush_pending_widget_values()
    if "meas_preset" not in st.session_state:
        base = DEFAULT_MEASUREMENTS.to_dict()
        # deep-link bridge from club LK: ?og=&ot=&ob=&dts=&dtp=&di=&vg=&shp=&sleeve_len=
        for key, qp in (
            ("OG", "og"),
            ("OT", "ot"),
            ("OB", "ob"),
            ("DTS", "dts"),
            ("DTP", "dtp"),
            ("DI", "di"),
            ("Vg", "vg"),
            ("ShP", "shp"),
            ("sleeve_len", "sleeve_len"),
        ):
            val = _qp_float(qp)
            if val is not None:
                base[key] = val
        st.session_state.meas_preset = base
    if "pattern_spec" not in st.session_state:
        spec = preset_skirt_straight()
        st.session_state.pattern_spec = spec.model_dump(mode="json")
        if _qp_float("di") is None:
            st.session_state.meas_preset["DI"] = suggested_di_cm(spec)
    mp = st.session_state.meas_preset
    widget_defaults = {
        "og_input": float(mp["OG"]),
        "ot_input": float(mp["OT"]),
        "ob_input": float(mp["OB"]),
        "dts_input": float(mp["DTS"]),
        "dtp_input": float(mp["DTP"]),
        "di_input": float(mp["DI"]),
        "vpk_input": float(mp["VPK"]),
        "shp_input": float(mp["ShP"]),
        "vg_input": float(mp["Vg"]),
        "cg_input": float(mp["Cg"]),
        "sleeve_len_input": float(mp.get("sleeve_len", 0.0)),
        "sleeve_w_input": float(mp.get("sleeve_w", 0.0)),
        "pruh_input": float(mp["Pruh"]),
        "ptal_input": float(mp["Ptal"]),
        "pbed_input": float(mp["Pbed"]),
    }
    for key, val in widget_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_spec(spec: PatternSpec, *, rebuild: bool = True) -> None:
    """Apply PatternSpec, sync ДИ from length preset, optionally request rebuild."""
    st.session_state.pattern_spec = spec.model_dump(mode="json")
    di = float(suggested_di_cm(spec))
    mp = dict(st.session_state.get("meas_preset") or DEFAULT_MEASUREMENTS.to_dict())
    mp["DI"] = di
    st.session_state.meas_preset = mp
    # Нельзя писать в di_input после number_input(key=…) — откладываем до следующего run
    _queue_widget_value("di_input", di)
    if rebuild:
        st.session_state.rebuild_requested = True


def run_build(m: Measurements, figure: FigureOptions) -> None:
    try:
        pieces = build_from_spec(m, st.session_state.pattern_spec, figure)
        exp = export_all(
            pieces,
            measurements=m,
            figure=figure,
            spec=parse_pattern_spec(st.session_state.pattern_spec),
            title="Atelier CAD",
        )
        st.session_state.pieces_ready = True
        st.session_state.last_export = exp
        st.session_state.build_error = None
    except PatternSpecError as exc:
        st.session_state.pieces_ready = False
        st.session_state.build_error = f"PatternSpec отклонён — PDF не создан. {exc}"
    except Exception as exc:  # noqa: BLE001
        st.session_state.pieces_ready = False
        st.session_state.build_error = f"Ошибка построения: {exc}"


_init_session()

# ---------- Sidebar: measurements & figure ----------
with st.sidebar:
    st.header("Мерки клиента (см)")
    if st.button("Сбросить мерки к пресету"):
        st.session_state.meas_preset = DEFAULT_MEASUREMENTS.to_dict()
        mp0 = st.session_state.meas_preset
        # Кнопка выше виджетов — можно писать в ключи напрямую; для единообразия через queue
        for key, val in (
            ("og_input", mp0["OG"]),
            ("ot_input", mp0["OT"]),
            ("ob_input", mp0["OB"]),
            ("dts_input", mp0["DTS"]),
            ("dtp_input", mp0["DTP"]),
            ("di_input", mp0["DI"]),
            ("vpk_input", mp0["VPK"]),
            ("shp_input", mp0["ShP"]),
            ("vg_input", mp0["Vg"]),
            ("cg_input", mp0["Cg"]),
            ("pruh_input", mp0["Pruh"]),
            ("ptal_input", mp0["Ptal"]),
            ("pbed_input", mp0["Pbed"]),
        ):
            st.session_state[key] = float(val)
        st.session_state.rebuild_requested = True
        st.rerun()

    OG = st.number_input("ОГ", 70.0, 150.0, key="og_input")
    OT = st.number_input("ОТ", 50.0, 140.0, key="ot_input")
    OB = st.number_input("ОБ", 70.0, 160.0, key="ob_input")
    DTS = st.number_input("ДТС", 30.0, 55.0, key="dts_input")
    DTP = st.number_input("ДТП", 30.0, 65.0, key="dtp_input")
    DI = st.number_input("ДИ / длина изделия", 20.0, 180.0, key="di_input")

    with st.expander("Дополнительные мерки", expanded=False):
        VPK = st.number_input("Впк", 30.0, 55.0, key="vpk_input")
        ShP = st.number_input("Шп", 8.0, 22.0, key="shp_input")
        Vg = st.number_input("Вг", 18.0, 45.0, key="vg_input")
        Cg = st.number_input("Цг", 12.0, 28.0, key="cg_input")
        sleeve_len = st.number_input(
            "Длина рукава (0 = по пресету стиля)",
            0.0,
            80.0,
            key="sleeve_len_input",
        )
        sleeve_w = st.number_input(
            "Окружность руки с прибавкой (0 = от проймы)",
            0.0,
            60.0,
            key="sleeve_w_input",
        )

    with st.expander("Прибавки и фигура", expanded=False):
        Pruh = st.slider("Грудь", 0.0, 12.0, key="pruh_input")
        Ptal = st.slider("Талия", 0.0, 12.0, key="ptal_input")
        Pbed = st.slider("Бёдра", 0.0, 12.0, key="pbed_input")
        bust = st.selectbox("Бюст", ["маленькая", "средняя", "полная"], index=1)
        shoulder = st.selectbox("Плечи", ["покатые", "нормальные", "прямые"], index=1)
        posture = st.selectbox("Осанка", ["сутулая", "нормальная", "перегибистая"], index=1)

    st.session_state.meas_preset = {
        "OG": OG,
        "OT": OT,
        "OB": OB,
        "DTS": DTS,
        "DTP": DTP,
        "DI": DI,
        "VPK": VPK,
        "ShP": ShP,
        "Vg": Vg,
        "Cg": Cg,
        "Pruh": Pruh,
        "Ptal": Ptal,
        "Pbed": Pbed,
        "sleeve_len": sleeve_len,
        "sleeve_w": sleeve_w,
    }

    st.divider()
    q = quota_status()
    if is_configured():
        st.caption("OpenRouter: ключ из окружения ✓")
        if q["limit"]:
            st.caption(f"Квота сегодня: {q['used']}/{q['limit']}")
        if not HOSTED:
            with st.expander("Сменить ключ OpenRouter", expanded=False):
                pasted = st.text_input(
                    "OPENROUTER_API_KEY",
                    type="password",
                    value="",
                    placeholder="sk-or-v1-…",
                    key="or_key_override",
                )
                if st.button("Принять новый ключ"):
                    try:
                        msg = accept_api_key(pasted, persist_env=False)
                        st.success(msg)
                    except OpenRouterKeyRejected as exc:
                        st.error(str(exc))
    else:
        st.subheader("Ключ OpenRouter")
        st.caption("Нужен для AI / Vision. Без ключа — офлайн-пресеты.")
        pasted = st.text_input(
            "OPENROUTER_API_KEY",
            type="password",
            value="",
            placeholder="sk-or-v1-…",
            key="or_key_new",
        )
        persist = False
        if not HOSTED:
            persist = st.checkbox("Сохранить в локальный .env", value=False)
        col_a, col_b = st.columns(2)
        with col_a:
            check_btn = st.button("Проверить ключ", use_container_width=True)
        with col_b:
            apply_btn = st.button("Принять ключ", type="primary", use_container_width=True)
        if check_btn:
            ok, msg = validate_api_key(pasted)
            st.session_state.openrouter_key_msg = msg
            st.session_state.openrouter_key_ok = ok
        if apply_btn:
            try:
                msg = accept_api_key(pasted, persist_env=persist)
                st.session_state.openrouter_key_msg = msg
                st.session_state.openrouter_key_ok = True
            except OpenRouterKeyRejected as exc:
                st.session_state.openrouter_key_msg = str(exc)
                st.session_state.openrouter_key_ok = False
        if "openrouter_key_msg" in st.session_state:
            if st.session_state.get("openrouter_key_ok"):
                st.success(st.session_state.openrouter_key_msg)
            else:
                st.error(st.session_state.openrouter_key_msg)

m = Measurements(
    OG=OG,
    OT=OT,
    OB=OB,
    DTS=DTS,
    DTP=DTP,
    DI=DI,
    VPK=VPK,
    ShP=ShP,
    Vg=Vg,
    Cg=Cg,
    Pruh=Pruh,
    Ptal=Ptal,
    Pbed=Pbed,
    sleeve_len=sleeve_len,
    sleeve_w=sleeve_w,
)
figure = FigureOptions(bust=bust, shoulder=shoulder, posture=posture)

tab_model, tab_ai, tab_vision, tab_nodes, tab_checklist, tab_help = st.tabs(
    [
        "Модель и чертёж",
        "AI → PatternSpec",
        "Vision (фото)",
        "Узлы (AI-1.4)",
        "Перед кроем",
        "Справка",
    ]
)

with tab_help:
    st.markdown(load_user_guide_md())
    st.divider()
    st.markdown("### Печать A4 (фрагмент)")
    st.markdown(PRINT_SCALE_GUIDE_MD)

with tab_nodes:
    st.markdown("### Консультант по узлам (черновик)")
    st.caption(
        "Карточки-заготовки. Полный контент — после офлайн-приёмки кроя. "
        "CAD не обещает посадку без макета."
    )
    nodes = (
        (
            "Пройма",
            "Сверьте длину проймы с окатом рукава (±1–1.5 см на посадку). "
            "При сильном расхождении — правьте прибавку к пройме или высоту оката, не «тяните» ткань.",
        ),
        (
            "Вытачка груди",
            "Раствор и направление зависят от Вг и полноты бюста. "
            "На макете проверьте, что конец вытачки не упирается в сосок и не ломает линию талии.",
        ),
        (
            "Посадка по талии/бёдрам",
            "ОТ/ОБ с прибавками должны совпасть с контрольными мерками на бумаге. "
            "Если макет тянет — сначала прибавки и баланс, потом длина изделия.",
        ),
    )
    for title, body in nodes:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(body)
    st.link_button("Написать куратору / в ЛК клуба", CURATOR_URL)

with tab_ai:
    st.markdown("### Текст → PatternSpec (OpenRouter)")
    if is_configured():
        st.success("Ключ OpenRouter активен — будет вызван API.")
    else:
        st.warning(
            "Ключ не задан — сработает офлайн-эвристика / пресет. "
            "Вставьте ключ в сайдбаре и нажмите «Принять ключ»."
        )
    description = st.text_area(
        "Описание изделия",
        value="платье-футляр миди, лодочка",
        height=100,
        help="Без мерок и ФИО. Пример: «юбка-трапеция миди» / «футболка»",
    )
    if st.button("Получить PatternSpec"):
        try:
            spec = describe_to_spec_or_preset(description)
            apply_spec(spec)
            st.success("PatternSpec получен — ДИ обновлён, чертёж пересобирается.")
            st.rerun()
        except QuotaExceeded as exc:
            st.error(str(exc))
            st.stop()
        except PatternSpecError as exc:
            st.error(str(exc))
            st.stop()

with tab_vision:
    st.markdown("### Фото → PatternSpec (Vision)")
    st.caption(
        "1–3 фото референса. Мерки и лица в модель не уходят как отдельные поля — "
        "только изображение + PatternSpec. Результат можно править в JSON ниже."
    )
    if not is_configured():
        st.warning("Нужен ключ OpenRouter в сайдбаре — без него Vision не вызывается.")
    uploads = st.file_uploader(
        "Фото изделия",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        help="До 3 файлов, каждый до ~4 МБ",
    )
    vision_hint = st.text_input(
        "Подсказка (опционально)",
        value="",
        placeholder="например: миди, без рукавов",
    )
    if st.button("Распознать PatternSpec", type="primary"):
        if not uploads:
            st.error("Загрузите хотя бы одно фото.")
        elif len(uploads) > 3:
            st.error("Максимум 3 фото.")
        else:
            try:
                images = [(f.getvalue(), f.name) for f in uploads[:3]]
                spec = vision_to_pattern_spec(images, hint=vision_hint)
                apply_spec(spec)
                st.success("PatternSpec из Vision получен.")
                st.rerun()
            except QuotaExceeded as exc:
                st.error(str(exc))
            except OpenRouterNotConfigured as exc:
                st.error(str(exc))
            except PatternSpecError as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ошибка Vision: {exc}")

with tab_model:
    st.markdown("### Выбор модели")
    labels = list(MODEL_PRESET_CATALOG.keys())
    if "model_preset_select" not in st.session_state:
        st.session_state.model_preset_select = (
            DEFAULT_MODEL_PRESET_LABEL
            if DEFAULT_MODEL_PRESET_LABEL in labels
            else labels[0]
        )

    selected = st.selectbox(
        "Модель (предустановка PatternSpec)",
        options=labels,
        key="model_preset_select",
        help="Выберите модель и нажмите «Применить» — ДИ и чертёж обновятся автоматически.",
    )
    apply_col, _ = st.columns([1, 2])
    with apply_col:
        apply_model = st.button("Применить модель", type="primary", use_container_width=True)
    if apply_model:
        try:
            apply_spec(build_preset_by_label(selected))
            st.rerun()
        except PatternSpecError as exc:
            st.error(str(exc))

    notes = (st.session_state.pattern_spec or {}).get("notes") or ""
    if notes:
        st.caption(f"Текущий пресет/заметки: {notes}")

    checks = check_pattern_spec(st.session_state.pattern_spec, m)
    if checks.errors:
        for err in checks.errors:
            st.error(err)
    for warn in checks.warnings:
        st.warning(warn)

    with st.expander("PatternSpec (JSON)", expanded=False):
        edited = st.text_area(
            "Редактор JSON",
            value=json.dumps(st.session_state.pattern_spec, ensure_ascii=False, indent=2),
            height=280,
            key="pattern_spec_editor",
            label_visibility="collapsed",
        )
        if st.button("Применить правки JSON"):
            try:
                data = json.loads(edited)
                parsed = parse_pattern_spec(data)
                apply_spec(parsed)
                st.success("JSON принят")
                st.rerun()
            except (json.JSONDecodeError, PatternSpecError) as exc:
                st.error(f"JSON отклонён: {exc}")

    build = st.button("Построить выкройку", type="primary")
    rebuild = bool(st.session_state.pop("rebuild_requested", False))
    if build or rebuild or not st.session_state.get("pieces_ready"):
        run_build(m, figure)

    if st.session_state.get("build_error"):
        st.error(st.session_state.build_error)

    if st.session_state.get("pieces_ready") and st.session_state.get("last_export"):
        exp: dict[str, Any] = st.session_state.last_export
        svg_text = (
            exp["svg"].decode("utf-8") if isinstance(exp["svg"], bytes) else str(exp["svg"])
        )
        st.markdown("#### Превью (SVG)")
        components.html(
            f'<div style="width:100%;overflow:auto;background:#faf7f0;padding:8px;'
            f'border-radius:8px">{svg_text}</div>',
            height=420,
            scrolling=True,
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.download_button(
            "PDF A4 (tiled)",
            data=exp["pdf"],
            file_name="pattern_A4.pdf",
            mime="application/pdf",
        )
        c2.download_button(
            "PDF A0",
            data=exp["pdf_a0"],
            file_name="pattern_A0.pdf",
            mime="application/pdf",
        )
        c3.download_button(
            "SVG",
            data=exp["svg"],
            file_name="pattern.svg",
            mime="image/svg+xml",
        )
        c4.download_button(
            "DXF",
            data=exp["dxf"],
            file_name="pattern.dxf",
            mime="application/dxf",
        )
        c5.download_button(
            "JSON schema",
            data=exp["json"],
            file_name="pattern.json",
            mime="application/json",
        )
        with st.expander("Инструкция: печать A4 без изменения масштаба", expanded=True):
            st.markdown(PRINT_SCALE_GUIDE_MD)

with tab_checklist:
    st.markdown("### Чеклист перед кроем")
    st.checkbox("Мерки свежие (не старше 3 месяцев) и сняты по одной методике")
    st.checkbox("Распечатан test square 5×5 см — сторона ровно 5 см")
    st.checkbox("Листы склеены по overlap-меткам без перекоса")
    st.checkbox("Контрольные мерки на бумаге сверены с паспортом (±1–1.5 см)")
    st.checkbox("Макет из макетной ткани до кроя основной")
    with st.expander("Как печатать A4 в масштабе 1:1", expanded=False):
        st.markdown(PRINT_SCALE_GUIDE_MD)
    st.info(
        "Посадка проверяется на макете. PDF не обещает идеальную посадку с первого раза."
    )
    st.markdown(
        "Нужна помощь на примерке? Заявка Fitting Concierge — в ЛК (P2), "
        "пока можно написать куратору пространства 3S Atelier."
    )
