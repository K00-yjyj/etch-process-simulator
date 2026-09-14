from dataclasses import dataclass
from typing import Dict, List

from etch_model import predict_etch


# ============================================================
# Literature references used as constraints
# ============================================================
# 1) Vyvoda et al., JVST A 16(6), 3247-3258 (1998)
#    DOI: 10.1116/1.581530
#    - SiO2-masked crystalline Si, TCP high-density plasma
#    - higher source/bias power and higher pressure -> higher etch rate
#    - HBr vs Cl2: ~50% lower etch rate but more vertical profiles
#    - higher bias reduced microtrenching under their conditions
#
# 2) Lee et al., JVST A 15(3), 573-578 (1997)
#    DOI: 10.1116/1.580686
#    - silicon shallow trench, planar ICP
#    - higher inductive power and bias voltage -> higher etch rate
#    - pure HBr gave positively angled profile
#    - adding Cl2 to HBr improved profile toward vertical
#    - O2 addition to Cl2 increased anisotropy
#
# IMPORTANT:
# These papers define DIRECTIONAL CONSTRAINTS only.
# Their absolute recipes/coefficients are NOT copied into our tool.


BASE = {
    "pressure": 50.0,
    "source_power": 880.0,
    "bias": 155.0,
    "etch_time": 1.0,
    "cl2_flow": 18.0,
    "hbr_flow": 120.0,
    "o2_flow": 3.0,
}

BASE_V1_OVERETCH = 312.0


@dataclass
class LiteratureCandidate:
    score: float
    pressure: float
    source_power: float
    bias: float
    cl2_flow: float
    hbr_flow: float
    o2_flow: float
    predicted_overetch: float
    predicted_total_depth: float
    profile_consistency_score: float
    recipe_distance: float


def _reactive_ratios(cl2_flow, hbr_flow):
    total = cl2_flow + hbr_flow

    if total <= 0:
        return 0.0, 0.0

    return (
        cl2_flow / total,
        hbr_flow / total,
    )


def literature_profile_score(
    pressure,
    source_power,
    bias,
    cl2_flow,
    hbr_flow,
    o2_flow,
):
    """
    0~1 literature-consistency score.

    This is NOT a measured sidewall angle.
    It only scores whether the candidate follows directions
    supported by Vyvoda 1998 and Lee 1997.

    Design logic:
    - HBr-dominant chemistry is favored over pure Cl2
      for vertical-profile tendency (Vyvoda).
    - pure HBr is not automatically best; retaining some Cl2
      is favored because Lee reported Cl2 addition to HBr
      improved verticality.
    - bias around or above the FAB baseline is mildly favored
      for anisotropy/microtrenching control.
    - O2 presence receives only a small score because Lee's
      direct anisotropy statement was for Cl2-dominant plasma.
    """
    cl2_ratio, hbr_ratio = _reactive_ratios(
        cl2_flow,
        hbr_flow,
    )

    score = 0.0

    # HBr-dominant chemistry:
    # 70% -> zero contribution, 90% -> full contribution.
    score += 0.35 * max(
        0.0,
        min(
            (hbr_ratio - 0.70) / 0.20,
            1.0,
        ),
    )

    # Some Cl2 retained in HBr:
    # broad consistency band, NOT an "optimum" from literature.
    if 0.08 <= cl2_ratio <= 0.20:
        score += 0.30
    else:
        distance = min(
            abs(cl2_ratio - 0.08),
            abs(cl2_ratio - 0.20),
        )
        score += max(
            0.0,
            0.30 - 1.5 * distance,
        )

    # Bias:
    # higher bias can improve anisotropy / reduce microtrenching,
    # but do not reward unlimited increase.
    score += 0.20 * max(
        0.0,
        min(
            (bias - 140.0) / 45.0,
            1.0,
        ),
    )

    # O2: small weight only.
    score += 0.10 * max(
        0.0,
        min(
            o2_flow / 3.0,
            1.0,
        ),
    )

    # Keep a small neutral floor.
    score += 0.05

    return min(score, 1.0)


def recipe_distance_from_fab(
    pressure,
    source_power,
    bias,
    cl2_flow,
    hbr_flow,
):
    """
    Mean normalized distance from the original FAB recipe.
    Lower is closer.
    """
    terms = [
        abs(pressure - BASE["pressure"])
        / BASE["pressure"],
        abs(source_power - BASE["source_power"])
        / BASE["source_power"],
        abs(bias - BASE["bias"])
        / BASE["bias"],
        abs(cl2_flow - BASE["cl2_flow"])
        / BASE["cl2_flow"],
        abs(hbr_flow - BASE["hbr_flow"])
        / BASE["hbr_flow"],
    ]

    return sum(terms) / len(terms)


def rank_candidate_recipes(
    target_depth_nm=760.0,
    top_n=10,
) -> List[Dict]:
    """
    Candidate search around the FAB recipe.

    Quantitative over-etch:
        existing V1 model

    Literature:
        only used to constrain/rank profile consistency.

    Therefore the output means:
        "follow-up experiment candidate inside the current model",
    NOT:
        "validated optimal FAB recipe".
    """
    candidates = []

    # Keep search reasonably near the FAB condition.
    pressures = [40.0, 45.0, 50.0]
    source_powers = [750.0, 820.0, 880.0]
    biases = [155.0, 170.0, 185.0]

    # Existing reactive total = 18 + 120 = 138 sccm.
    reactive_total = 138.0

    # HBr-dominant but retain some Cl2.
    hbr_ratios = [
        0.82,
        0.85,
        0.87,
        0.90,
    ]

    for pressure in pressures:
        for source_power in source_powers:
            for bias in biases:
                for hbr_ratio in hbr_ratios:
                    hbr_flow = (
                        reactive_total * hbr_ratio
                    )
                    cl2_flow = (
                        reactive_total - hbr_flow
                    )

                    result = predict_etch(
                        pressure=pressure,
                        source_power=source_power,
                        bias=bias,
                        etch_time=1.0,
                        cl2_flow=cl2_flow,
                        hbr_flow=hbr_flow,
                        o2_flow=3.0,
                    )

                    profile_score = (
                        literature_profile_score(
                            pressure=pressure,
                            source_power=source_power,
                            bias=bias,
                            cl2_flow=cl2_flow,
                            hbr_flow=hbr_flow,
                            o2_flow=3.0,
                        )
                    )

                    distance = recipe_distance_from_fab(
                        pressure=pressure,
                        source_power=source_power,
                        bias=bias,
                        cl2_flow=cl2_flow,
                        hbr_flow=hbr_flow,
                    )

                    # Lower is better.
                    #
                    # 70%: lower V1 over-etch
                    # 20%: paper-consistent profile tendency
                    # 10%: stay near actual FAB recipe
                    #
                    # These are ranking weights, not physical coefficients.
                    score = (
                        0.70
                        * (
                            result.etch_depth
                            / BASE_V1_OVERETCH
                        )
                        + 0.20
                        * (1.0 - profile_score)
                        + 0.10
                        * distance
                    )

                    candidates.append(
                        LiteratureCandidate(
                            score=score,
                            pressure=pressure,
                            source_power=source_power,
                            bias=bias,
                            cl2_flow=cl2_flow,
                            hbr_flow=hbr_flow,
                            o2_flow=3.0,
                            predicted_overetch=(
                                result.etch_depth
                            ),
                            predicted_total_depth=(
                                target_depth_nm
                                + result.etch_depth
                            ),
                            profile_consistency_score=(
                                profile_score
                            ),
                            recipe_distance=distance,
                        )
                    )

    candidates.sort(
        key=lambda item: item.score
    )

    output = []

    for item in candidates[:top_n]:
        output.append(
            {
                "Score": round(
                    item.score,
                    4,
                ),
                "Pressure (mTorr)": round(
                    item.pressure,
                    1,
                ),
                "Source (W)": round(
                    item.source_power,
                    1,
                ),
                "Bias (V)": round(
                    item.bias,
                    1,
                ),
                "Cl2 (sccm)": round(
                    item.cl2_flow,
                    1,
                ),
                "HBr (sccm)": round(
                    item.hbr_flow,
                    1,
                ),
                "O2 (sccm)": round(
                    item.o2_flow,
                    1,
                ),
                "V1 Pred. Over-etch (nm)": round(
                    item.predicted_overetch,
                    1,
                ),
                "Pred. Total Depth (nm)": round(
                    item.predicted_total_depth,
                    1,
                ),
                "Literature Profile Score": round(
                    item.profile_consistency_score,
                    3,
                ),
                "Recipe Distance": round(
                    item.recipe_distance,
                    3,
                ),
            }
        )

    return output


def literature_summary():
    return [
        {
            "paper": (
                "Vyvoda et al., JVST A 16(6), "
                "3247-3258 (1998)"
            ),
            "doi": "10.1116/1.581530",
            "used_for": (
                "crystalline-Si: source/bias/pressure "
                "etch-rate direction; HBr vertical-profile "
                "tendency; bias/microtrenching direction"
            ),
        },
        {
            "paper": (
                "Lee et al., JVST A 15(3), "
                "573-578 (1997)"
            ),
            "doi": "10.1116/1.580686",
            "used_for": (
                "Si trench: inductive/bias etch-rate "
                "direction; Cl2 addition to HBr for "
                "more vertical profile; O2/aniso direction"
            ),
        },
    ]
