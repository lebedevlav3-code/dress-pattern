"""Unit tests for PatternSpec length helpers (no Streamlit)."""

from atelier_cad.pattern_spec import (
    LengthPreset,
    preset_dress_sheath_boat_midi,
    preset_skirt_straight,
    preset_sleeve_set_in_long,
    preset_t_shirt,
    suggested_di_cm,
)


def test_suggested_di_skirt_midi() -> None:
    assert suggested_di_cm(preset_skirt_straight()) == 70.0


def test_suggested_di_dress_midi() -> None:
    assert suggested_di_cm(preset_dress_sheath_boat_midi()) == 70.0


def test_suggested_di_uses_length_cm() -> None:
    assert suggested_di_cm(preset_sleeve_set_in_long()) == 58.0
    assert suggested_di_cm(preset_t_shirt()) == 62.0


def test_suggested_di_custom_length_preset() -> None:
    spec = preset_skirt_straight(length=LengthPreset.MAXI)
    assert suggested_di_cm(spec) == 110.0


def test_model_catalog_builds() -> None:
    from atelier_cad.pattern_spec import MODEL_PRESET_CATALOG, build_preset_by_label

    assert len(MODEL_PRESET_CATALOG) >= 12
    for label in MODEL_PRESET_CATALOG:
        spec = build_preset_by_label(label)
        assert suggested_di_cm(spec) > 0


if __name__ == "__main__":
    test_suggested_di_skirt_midi()
    test_suggested_di_dress_midi()
    test_suggested_di_uses_length_cm()
    test_suggested_di_custom_length_preset()
    test_model_catalog_builds()
    print("suggested_di OK")
