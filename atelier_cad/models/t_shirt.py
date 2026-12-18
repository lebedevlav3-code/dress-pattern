"""T-shirt drafting — relaxed bodice block with short sleeves (ЕМКО grid)."""

from __future__ import annotations

import numpy as np

from atelier_cad.armscye import back_armscye_curve, front_armscye_curve
from atelier_cad.drafting import calculate_grid
from atelier_cad.geometry import PatternPiece, apply_seam_allowance, quadratic_bezier
from atelier_cad.measurements import FigureOptions, Measurements
from atelier_cad.pattern_spec import Neckline, PatternSpec, SleeveStyle, resolve_length_cm


def draft_t_shirt(
    m: Measurements,
    spec: PatternSpec,
    figure: FigureOptions | None = None,
) -> list[PatternPiece]:
    """
    Front + back t-shirt blocks with relaxed ease.
    Default: round neck + short sleeves. Hem near hip / above knee by length preset.
    """
    fig = figure or FigureOptions()
    # Extra ease for knit/t-shirt silhouette
    bust_ease = max(spec.ease.bust_cm if spec.ease.bust_cm > 0 else m.Pruh, 6.0)
    waist_ease = max(spec.ease.waist_cm if spec.ease.waist_cm > 0 else m.Ptal, 8.0)
    hip_ease = max(spec.ease.hip_cm if spec.ease.hip_cm > 0 else m.Pbed, 6.0)

    length = resolve_length_cm(spec, fallback_di=m.DI)
    # T-shirt defaults shorter than dress DI if DI looks like full garment
    if spec.length_cm is None and m.DI >= 90:
        length = min(length, 65.0)

    m_work = Measurements(
        OG=m.OG,
        OT=m.OT,
        OB=m.OB,
        DTS=m.DTS,
        DTP=m.DTP,
        DI=length,
        VPK=m.VPK,
        ShP=m.ShP,
        Vg=m.Vg,
        Cg=m.Cg,
        Pruh=bust_ease,
        Ptal=waist_ease,
        Pbed=hip_ease,
        sleeve_len=m.sleeve_len,
        sleeve_w=m.sleeve_w,
        pr_len=m.pr_len,
    )
    grid = calculate_grid(m_work, fig)
    back = _draft_back(m_work, grid, fig, spec)
    front = _draft_front(m_work, grid, fig, spec)
    pieces = [back, front]

    sleeve = spec.sleeve
    if sleeve == SleeveStyle.NONE:
        sleeve = SleeveStyle.SHORT
    if sleeve != SleeveStyle.NONE:
        from atelier_cad.models.sleeve import draft_sleeve_set_in

        sleeve_spec = spec.model_copy(update={"sleeve": sleeve})
        pieces.extend(draft_sleeve_set_in(m_work, sleeve_spec, fig))
    return pieces


def _draft_back(m: Measurements, grid: dict, opts: FigureOptions, spec: PatternSpec) -> PatternPiece:
    W, L, D = grid["W"], grid["L"], grid["D"]
    o = opts.to_dict()
    neck_w = (m.OG / 13) + 2.8
    neck_h = neck_w / 2.6

    if spec.neckline == Neckline.BOAT:
        neck_w = neck_w + 1.2
        neck_h = max(1.0, neck_h * 0.5)
        neck_pts = quadratic_bezier(
            (0.0, 0.0),
            (neck_w * 0.62, -neck_h * 0.08),
            (neck_w, -neck_h),
            n=14,
        )
    elif spec.neckline == Neckline.V:
        neck_pts = quadratic_bezier(
            (0.0, 0.0),
            (neck_w * 0.2, -neck_h * 0.15),
            (neck_w, -neck_h * 0.9),
            n=14,
        )
    else:
        # ROUND / JEWEL default for tees
        neck_pts = quadratic_bezier(
            (0.0, 0.0),
            (neck_w * 0.45, -neck_h * 0.12),
            (neck_w, -neck_h),
            n=14,
        )

    angle = 12 + (5 if o.get("shoulder") == "покатые" else -4 if o.get("shoulder") == "прямые" else 0)
    rad = np.radians(angle)
    # Soft shoulder (less dart than woven sheath)
    dart_val = 0.8 if o.get("posture") != "сутулая" else 1.2
    sh_len = m.ShP + dart_val * 0.4
    sh_x = neck_w + sh_len * np.cos(rad)
    sh_y = neck_pts[-1][1] + sh_len * np.sin(rad)

    center_arm = W["back"] + W["arm"] / 2
    armscye = back_armscye_curve(
        (float(sh_x), float(sh_y)),
        w_back=W["back"],
        w_arm=W["arm"],
        depth_g=L["G"],
        n=22,
    )

    # Soft side: less waist suppression than sheath
    side_val = D["side"] / 4
    waist_x = center_arm - side_val
    hip_excess = (m.OB / 2 + m.Pbed / 2) - W["total"]
    hip_x = center_arm + max(0.0, hip_excess / 2)
    # Slight A for tee hem ease
    hem_x = hip_x + 1.5

    sew: list[tuple[float, float]] = []
    sew.extend(neck_pts)
    sew.append((sh_x, float(sh_y)))
    sew.extend(armscye[1:])
    sew.append((waist_x, L["T"]))
    if L["N"] > L["B"] + 1.0:
        sew.append((hip_x, L["B"]))
        sew.append((hem_x, L["N"]))
        hip_notch = (hip_x, L["B"])
    else:
        sew.append((hem_x, L["N"]))
        hip_notch = (hem_x, L["N"])
    sew.append((0.0, L["N"]))
    sew.append((0.0, 0.0))

    cut = apply_seam_allowance(sew, spec.seam_allowance_cm, fold_on_x0=True)
    return PatternPiece(
        name="Спинка футболки",
        cut_outline=cut,
        sew_outline=sew,
        darts=[],
        notches=[(center_arm, L["G"]), (waist_x, L["T"]), hip_notch],
        grainline=((1.5, 2.0), (1.5, L["N"] - 2.0)),
        labels=[((W["back"] * 0.35, L["T"]), "Спинка"), ((0.6, 2.0), "СС")],
        seam_allowance_cm=spec.seam_allowance_cm,
        hem_allowance_cm=min(spec.hem_allowance_cm, 3.0),
    )


def _draft_front(m: Measurements, grid: dict, opts: FigureOptions, spec: PatternSpec) -> PatternPiece:
    W, L, D = grid["W"], grid["L"], grid["D"]
    bal = m.DTP - m.DTS
    start_y = -bal
    front_w = W["front"] + W["arm"] / 2

    neck_w = (m.OG / 13) + 3.2
    if spec.neckline == Neckline.BOAT:
        neck_depth = 1.4
        neck_w = neck_w + 1.5
        neck_pts = quadratic_bezier(
            (0.0, start_y),
            (neck_w * 0.55, start_y + neck_depth * 0.2),
            (neck_w, start_y + neck_depth),
            n=14,
        )
    elif spec.neckline == Neckline.V:
        neck_depth = neck_w + 2.0
        neck_pts = quadratic_bezier(
            (0.0, start_y),
            (neck_w * 0.12, start_y + neck_depth * 0.92),
            (neck_w, start_y + neck_depth * 0.38),
            n=16,
        )
    else:
        neck_depth = neck_w + 0.8
        neck_pts = quadratic_bezier(
            (0.0, start_y),
            (neck_w * 0.2, start_y + neck_depth * 0.95),
            (neck_w, start_y + neck_depth * 0.42),
            n=16,
        )

    o = opts.to_dict()
    angle = 12 + (5 if o.get("shoulder") == "покатые" else -4 if o.get("shoulder") == "прямые" else 0)
    rad = np.radians(angle)
    sh_len = m.ShP
    sh_x = neck_pts[-1][0] + sh_len * np.cos(rad)
    sh_y = neck_pts[-1][1] + sh_len * np.sin(rad)

    underarm = (front_w, L["G"])
    armscye = front_armscye_curve(
        (float(sh_x), float(sh_y)),
        underarm,
        depth_g=L["G"],
        n=22,
    )

    side_val = D["side"] / 4
    waist_x = front_w - side_val
    hip_excess = (m.OB / 2 + m.Pbed / 2) - W["total"]
    hip_x = front_w + max(0.0, hip_excess / 2)
    hem_x = hip_x + 1.5

    sew: list[tuple[float, float]] = []
    sew.extend([(float(x), float(y)) for x, y in neck_pts])
    sew.append((float(sh_x), float(sh_y)))
    sew.extend([(float(x), float(y)) for x, y in armscye[1:]])
    sew.append((waist_x, L["T"]))
    if L["N"] > L["B"] + 1.0:
        sew.append((hip_x, L["B"]))
        sew.append((hem_x, L["N"]))
        hip_notch_raw = (hip_x, L["B"])
    else:
        sew.append((hem_x, L["N"]))
        hip_notch_raw = (hem_x, L["N"])
    sew.append((0.0, L["N"]))
    sew.append((0.0, start_y))

    min_y = min(y for _, y in sew)
    sew_shifted = [(x, y - min_y) for x, y in sew]

    cut = apply_seam_allowance(sew_shifted, spec.seam_allowance_cm, fold_on_x0=True)
    return PatternPiece(
        name="Перед футболки",
        cut_outline=cut,
        sew_outline=sew_shifted,
        darts=[],  # knit tee — no woven bust dart
        notches=[
            (front_w, L["G"] - min_y),
            (waist_x, L["T"] - min_y),
            (hip_notch_raw[0], hip_notch_raw[1] - min_y),
        ],
        grainline=((1.5, 2.0), (1.5, L["N"] - min_y - 2.0)),
        labels=[
            ((front_w * 0.3, (L["T"] - min_y)), "Перед"),
            ((0.6, 2.0), "СН"),
        ],
        seam_allowance_cm=spec.seam_allowance_cm,
        hem_allowance_cm=min(spec.hem_allowance_cm, 3.0),
    )
