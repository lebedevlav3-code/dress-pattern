"""Глубокий математический и геометрический аудит формул Atelier CAD."""

from __future__ import annotations

import math
from dataclasses import dataclass

from atelier_cad.armscye import polyline_length
from atelier_cad.export import export_all
from atelier_cad.measurements import FigureOptions, Measurements
from atelier_cad.models import build_from_spec
from atelier_cad.pattern_spec import (
    EaseSpec,
    GarmentType,
    LengthPreset,
    Neckline,
    PatternSpec,
    Silhouette,
    SleeveStyle,
)


@dataclass
class AuditCase:
    label: str
    m: Measurements


CASES = [
    AuditCase(
        "Типовая 48 (96-76-104)",
        Measurements(
            OG=96, OT=76, OB=104, DTS=42, DTP=44, DI=100,
            VPK=42, ShP=13, Vg=27, Cg=10, Pruh=4, Ptal=2, Pbed=2,
            sleeve_len=60,
        ),
    ),
    AuditCase(
        "Миниатюрная 40 (80-62-88)",
        Measurements(
            OG=80, OT=62, OB=88, DTS=38, DTP=40, DI=92,
            VPK=39, ShP=11.5, Vg=24, Cg=8.5, Pruh=4, Ptal=2, Pbed=2,
            sleeve_len=56,
        ),
    ),
    AuditCase(
        "Груша 44/50 (88-70-108)",
        Measurements(
            OG=88, OT=70, OB=108, DTS=41, DTP=43, DI=100,
            VPK=41, ShP=12.5, Vg=26, Cg=9.5, Pruh=4, Ptal=2, Pbed=2,
            sleeve_len=59,
        ),
    ),
    AuditCase(
        "Плюс-сайз 58 (116-98-124)",
        Measurements(
            OG=116, OT=98, OB=124, DTS=44, DTP=48, DI=108,
            VPK=45, ShP=14.5, Vg=31, Cg=11.5, Pruh=5, Ptal=2, Pbed=3,
            sleeve_len=62,
        ),
    ),
    AuditCase(
        "Укороченный верх DI=55 (выше линии бёдер)",
        Measurements(
            OG=96, OT=76, OB=104, DTS=42, DTP=44, DI=55,
            VPK=42, ShP=13, Vg=27, Cg=10, Pruh=4, Ptal=2, Pbed=2,
            sleeve_len=58,
        ),
    ),
]


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _piece_local_sew(piece) -> list[tuple[float, float]]:
    """Переводит sew_outline в локальные координаты детали (min_x=0, min_y=0)."""
    min_x = min(x for x, _ in piece.sew_outline)
    min_y = min(y for _, y in piece.sew_outline)
    return [(x - min_x, y - min_y) for x, y in piece.sew_outline]


def _piece_local_cut(piece) -> list[tuple[float, float]]:
    min_x = min(x for x, _ in piece.sew_outline)
    min_y = min(y for _, y in piece.sew_outline)
    return [(x - min_x, y - min_y) for x, y in piece.cut_outline]


def _width_at_y(sew: list[tuple[float, float]], target_y: float, tol: float = 0.25) -> float | None:
    xs = [x for x, y in sew if abs(y - target_y) <= tol and x > 0.01]
    return max(xs) if xs else None


def audit_skirt(case: AuditCase) -> list[str]:
    issues: list[str] = []
    spec = PatternSpec(
        garment_type=GarmentType.SKIRT_STRAIGHT,
        silhouette=Silhouette.STRAIGHT,
        length_cm=60.0,
        ease=EaseSpec(waist_cm=2.0, hip_cm=2.0),
    )
    front, back = build_from_spec(case.m, spec, FigureOptions())
    f_sew = _piece_local_sew(front)
    b_sew = _piece_local_sew(back)
    f_cut = _piece_local_cut(front)

    # 1. Проверка обхвата талии после закрытия вытачек
    f_waist_raw = _width_at_y(f_sew, 0.0) or 0.0
    b_waist_raw = _width_at_y(b_sew, 0.0) or 0.0
    f_darts = sum(abs(d[2][0] - d[0][0]) for d in front.darts)
    b_darts = sum(abs(d[2][0] - d[0][0]) for d in back.darts)
    finished_waist = 2.0 * ((f_waist_raw - f_darts) + (b_waist_raw - b_darts))
    target_waist = case.m.OT + 2.0
    if abs(finished_waist - target_waist) > 0.5:
        issues.append(
            f"[ЮБКА] Талия после вытачек = {finished_waist:.1f} см вместо {target_waist:.1f} см "
            f"(ошибка {finished_waist - target_waist:+.1f} см)"
        )

    # 2. Проверка обхвата бёдер
    f_hip = _width_at_y(f_sew, 18.0) or 0.0
    b_hip = _width_at_y(b_sew, 18.0) or 0.0
    finished_hip = 2.0 * (f_hip + b_hip)
    target_hip = case.m.OB + 2.0
    if abs(finished_hip - target_hip) > 0.5:
        issues.append(
            f"[ЮБКА] Бёдра = {finished_hip:.1f} см вместо {target_hip:.1f} см "
            f"(ошибка {finished_hip - target_hip:+.1f} см)"
        )

    # 3. Проверка припуска по сгибу (x=0 не должен уходить в отрицательный x)
    min_cut_x = min(x for x, _ in f_cut)
    if min_cut_x < -0.05:
        issues.append(
            f"[ЮБКА] Лишний припуск по линии сгиба СН: min_cut_x = {min_cut_x:.2f} см"
        )

    # 4. Проверка А-силуэта: длина бокового шва переда vs спинки
    spec_a = spec.model_copy(
        update={"garment_type": GarmentType.SKIRT_A_LINE, "silhouette": Silhouette.A_LINE}
    )
    fa, ba = build_from_spec(case.m, spec_a, FigureOptions())
    f_side_len = _dist(fa.sew_outline[1], fa.sew_outline[2]) + _dist(fa.sew_outline[2], fa.sew_outline[3])
    b_side_len = _dist(ba.sew_outline[1], ba.sew_outline[2]) + _dist(ba.sew_outline[2], ba.sew_outline[3])
    if abs(f_side_len - b_side_len) > 0.3:
        issues.append(
            f"[ЮБКА А-силуэт] Разная длина бокового шва: перед {f_side_len:.2f} см vs спинка {b_side_len:.2f} см"
        )

    return issues


def audit_sheath_and_sleeve(case: AuditCase) -> list[str]:
    issues: list[str] = []
    spec = PatternSpec(
        garment_type=GarmentType.DRESS_SHEATH,
        silhouette=Silhouette.FITTED,
        neckline=Neckline.ROUND,
        sleeve=SleeveStyle.LONG,
        length_cm=case.m.DI,
        ease=EaseSpec(bust_cm=case.m.Pruh, waist_cm=case.m.Ptal, hip_cm=case.m.Pbed),
    )
    back, front, sleeve = build_from_spec(case.m, spec, FigureOptions())
    b_min_x = min(x for x, _ in back.sew_outline)
    f_min_x = min(x for x, _ in front.sew_outline)
    b_min_y = min(y for _, y in back.sew_outline)
    f_cut = _piece_local_cut(front)

    # 1. Проверка бёдер (только если изделие достигает линии бёдер DTS + 19 см)
    reaches_hip = case.m.DI > (case.m.DTS + 20.0)
    b_hip_x = back.notches[2][0] - b_min_x
    f_hip_x = front.notches[2][0] - f_min_x
    full_hip = 2.0 * (b_hip_x + f_hip_x)
    target_hip = case.m.OB + case.m.Pbed
    if reaches_hip and abs(full_hip - target_hip) > 1.0:
        issues.append(
            f"[ФУТЛЯР] Обхват бёдер = {full_hip:.1f} см вместо {target_hip:.1f} см "
            f"(ошибка {full_hip - target_hip:+.1f} см)"
        )

    # 2. Проверка отсутствия самопересечения бокового шва (Y монотонно растёт от проймы к низу)
    b_waist_y = back.notches[1][1]
    b_hip_y = back.notches[2][1]
    b_hem_y = max(y for _, y in back.sew_outline)
    if b_hip_y > b_hem_y + 0.05 or b_waist_y > b_hip_y + 0.05:
        issues.append(
            f"[ФУТЛЯР] Самопересечение бокового шва: waist_y={b_waist_y:.1f}, hip_y={b_hip_y:.1f}, hem_y={b_hem_y:.1f}"
        )

    # 3. Проверка соотношения длины оката рукава и проймы
    label_texts = [txt for _, txt in sleeve.labels if "окат≈" in txt]
    if label_texts:
        txt = label_texts[0]
        parts = txt.replace(" см", "").split("/")
        cap_v = float(parts[0].split("≈")[1])
        arm_v = float(parts[1].split("≈")[1])
        ease = cap_v - arm_v
        if ease < 0.5 or ease > 5.0:
            issues.append(
                f"[РУКАВ] Некорректная посадка оката: окат={cap_v:.1f} см, пройма={arm_v:.1f} см "
                f"(посадка {ease:+.1f} см, норма +1.5..+3.5 см)"
            )

    # 4. Проверка припуска по линии сгиба СН
    min_front_cut_x = min(x for x, _ in f_cut)
    if min_front_cut_x < -0.05:
        issues.append(
            f"[ФУТЛЯР] Лишний припуск по сгибу СН: min_cut_x = {min_front_cut_x:.2f} см"
        )

    # 5. Проверка экспорта 1:1 (PDF A4, PDF A0, SVG, DXF)
    exported = export_all(
        [back, front, sleeve],
        measurements=case.m,
        figure=FigureOptions(),
        spec=spec,
        title=case.label,
    )
    if not exported["pdf"].startswith(b"%PDF-"):
        issues.append("[ЭКСПОРТ] Невалидный PDF A4")
    if not exported["pdf_a0"].startswith(b"%PDF-"):
        issues.append("[ЭКСПОРТ] Невалидный PDF A0")
    if b"<svg" not in exported["svg"]:
        issues.append("[ЭКСПОРТ] Невалидный SVG")
    if b"SECTION" not in exported["dxf"] or b"EOF" not in exported["dxf"]:
        issues.append("[ЭКСПОРТ] Невалидный DXF")

    return issues


def main() -> int:
    total_issues = 0
    for case in CASES:
        print(f"=== {case.label} ===")
        issues = audit_skirt(case) + audit_sheath_and_sleeve(case)
        if not issues:
            print("  OK")
        else:
            for iss in issues:
                print(f"  FAIL: {iss}")
            total_issues += len(issues)
    print(f"\nИТОГО НАЙДЕНО ПРОБЛЕМ: {total_issues}")
    return 1 if total_issues > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
