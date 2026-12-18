"""Автопроверки PatternSpec перед построением (без LLM)."""

from __future__ import annotations

from dataclasses import dataclass

from atelier_cad.measurements import Measurements
from atelier_cad.pattern_spec import (
    GarmentType,
    Neckline,
    PatternSpec,
    PatternSpecError,
    SleeveStyle,
    parse_pattern_spec,
    resolve_length_cm,
)


@dataclass(frozen=True)
class SpecCheckResult:
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors


def check_pattern_spec(
    spec: PatternSpec | dict,
    measurements: Measurements | None = None,
) -> SpecCheckResult:
    """
    Жёсткие ошибки → нельзя строить PDF.
    Предупреждения → можно, но показать в UI.
    """
    errors: list[str] = []
    warnings: list[str] = []

    try:
        parsed = parse_pattern_spec(spec)
    except PatternSpecError as exc:
        return SpecCheckResult(errors=[str(exc)], warnings=[])

    if parsed.seam_allowance_cm < 0.7:
        warnings.append("Припуск шва < 0.7 см — мало для большинства тканей.")
    if parsed.hem_allowance_cm < 2.0 and parsed.garment_type != GarmentType.SLEEVE_SET_IN:
        warnings.append("Припуск низа < 2 см — проверьте подгиб.")

    if parsed.garment_type in (GarmentType.SKIRT_STRAIGHT, GarmentType.SKIRT_A_LINE):
        if parsed.neckline != Neckline.NONE:
            errors.append("У юбки не должно быть горловины.")
        if parsed.sleeve != SleeveStyle.NONE:
            errors.append("У юбки не должно быть рукава.")

    if parsed.garment_type == GarmentType.DRESS_SHEATH:
        if parsed.neckline == Neckline.NONE:
            warnings.append("У платья-футляра нет горловины — будет подставлена лодочка.")

    if parsed.garment_type == GarmentType.T_SHIRT:
        if parsed.neckline == Neckline.NONE:
            warnings.append("У футболки нет горловины — будет круглая.")
        if parsed.sleeve == SleeveStyle.NONE:
            warnings.append("Рукав none — для футболки будет короткий.")
        if parsed.ease.bust_cm < 4.0:
            warnings.append("Малая прибавка по груди для футболки (< 4 см).")

    if parsed.garment_type == GarmentType.SLEEVE_SET_IN and not parsed.pieces:
        errors.append("Рукав без деталей pieces.")

    length = resolve_length_cm(parsed, fallback_di=measurements.DI if measurements else None)
    if length < 20:
        errors.append(f"Длина изделия слишком мала: {length:.1f} см.")
    if parsed.garment_type == GarmentType.T_SHIRT and length > 90:
        warnings.append(
            f"Длина футболки {length:.1f} см — скорее платье; проверьте length/DI."
        )

    if measurements is not None:
        meas_errors = measurements.validate()
        errors.extend(meas_errors)
        if measurements.OG < 70 or measurements.OG > 150:
            warnings.append("ОГ вне обычного диапазона 70–150 см.")
        if (
            parsed.sleeve != SleeveStyle.NONE
            and parsed.garment_type != GarmentType.SKIRT_STRAIGHT
            and (not measurements.sleeve_len or measurements.sleeve_len <= 0)
        ):
            warnings.append(
                "Длина рукава в мерках = 0 — будет взята из стиля рукава PatternSpec."
            )

    return SpecCheckResult(errors=errors, warnings=warnings)


def assert_spec_buildable(
    spec: PatternSpec | dict,
    measurements: Measurements | None = None,
) -> PatternSpec:
    """Validate + hard checks; raise PatternSpecError if not buildable."""
    parsed = parse_pattern_spec(spec)
    result = check_pattern_spec(parsed, measurements)
    if not result.ok:
        raise PatternSpecError("; ".join(result.errors))
    return parsed
