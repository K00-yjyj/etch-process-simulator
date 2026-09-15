from typing import Dict, List

from etch_model import predict_etch


# ============================================================
# FAB anchor / target
# ============================================================
FAB_BASE_RECIPE = {
    "pressure": 50.0,
    "source_power": 880.0,
    "bias": 155.0,
    "etch_time": 1.0,
    "cl2_flow": 18.0,
    "hbr_flow": 120.0,
    "o2_flow": 3.0,
}

FAB_BASE_TOTAL_DEPTH_NM = 1058.0
TARGET_DEPTH_NM = 760.0
TARGET_TOP_CD_NM = 95.0


# ============================================================
# Literature-guided profile consistency
# ============================================================
# References are used for DIRECTIONAL constraints only.
#
# 1) Vyvoda et al., JVST A 16(6), 3247-3258 (1998)
#    DOI: 10.1116/1.581530
#    crystalline Si / high-density plasma
#    source, bias, pressure, Cl2/HBr effects
#
# 2) Lee et al., JVST A 15(3), 573-578 (1997)
#    DOI: 10.1116/1.580686
#    Si trench / ICP / Cl2-HBr chemistry
#
# Absolute coefficients and optimal recipes are NOT copied.


def _reactive_ratios(cl2_flow: float, hbr_flow: float):
    total = cl2_flow + hbr_flow
    if total <= 0:
        return 0.0, 0.0

    return cl2_flow / total, hbr_flow / total


def literature_profile_score(
    pressure: float,
    source_power: float,
    bias: float,
    cl2_flow: float,
    hbr_flow: float,
    o2_flow: float,
) -> float:
    """
    0~1 literature-consistency indicator.

    IMPORTANT:
    - This is NOT measured sidewall angle.
    - This is NOT model accuracy.
    - It is only a screening indicator for whether the chemistry /
      bias direction is broadly consistent with the reviewed studies.
    """
    cl2_ratio, hbr_ratio = _reactive_ratios(
        cl2_flow,
        hbr_flow,
    )

    score = 0.0

    # HBr-dominant chemistry favored for vertical-profile tendency.
    score += 0.35 * max(
        0.0,
        min(
            (hbr_ratio - 0.70) / 0.20,
            1.0,
        ),
    )

    # Retain some Cl2 instead of pure HBr.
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

    # Keep sufficient bias for ion directionality.
    score += 0.20 * max(
        0.0,
        min(
            (bias - 140.0) / 45.0,
            1.0,
        ),
    )

    # O2 influence receives only a small screening weight.
    score += 0.10 * max(
        0.0,
        min(
            o2_flow / 3.0,
            1.0,
        ),
    )

    score += 0.05

    return min(score, 1.0)


def recipe_distance_from_fab(
    pressure: float,
    source_power: float,
    bias: float,
    cl2_flow: float,
    hbr_flow: float,
) -> float:
    """
    Mean normalized distance from the original FAB recipe.
    Used only as a tie-breaker.
    """
    terms = [
        abs(pressure - FAB_BASE_RECIPE["pressure"])
        / FAB_BASE_RECIPE["pressure"],
        abs(source_power - FAB_BASE_RECIPE["source_power"])
        / FAB_BASE_RECIPE["source_power"],
        abs(bias - FAB_BASE_RECIPE["bias"])
        / FAB_BASE_RECIPE["bias"],
        abs(cl2_flow - FAB_BASE_RECIPE["cl2_flow"])
        / FAB_BASE_RECIPE["cl2_flow"],
        abs(hbr_flow - FAB_BASE_RECIPE["hbr_flow"])
        / FAB_BASE_RECIPE["hbr_flow"],
    ]

    return sum(terms) / len(terms)


def _v1_rate_proxy(
    pressure: float,
    source_power: float,
    bias: float,
    cl2_flow: float,
    hbr_flow: float,
    o2_flow: float,
) -> float:
    """
    V1 model is used as a RELATIVE etch-rate proxy.

    etch_time is fixed to 1.0 so result.etch_depth is proportional
    to the V1 etch rate.
    """
    result = predict_etch(
        pressure=pressure,
        source_power=source_power,
        bias=bias,
        etch_time=1.0,
        cl2_flow=cl2_flow,
        hbr_flow=hbr_flow,
        o2_flow=o2_flow,
    )

    return float(result.etch_depth)


def rank_target_recipe_candidates(
    target_depth_nm: float = TARGET_DEPTH_NM,
    top_n: int = 10,
) -> List[Dict]:
    """
    Automatic grid search.

    Calculation:
        predicted_depth
        = actual FAB anchor depth
          x V1 relative etch-rate factor
          x relative etch-time factor

    Search ranking:
      1) minimum target-depth error
      2) higher literature profile-consistency
      3) smaller distance from original FAB recipe

    No post-hoc coefficient fitting is performed to force the target.
    """
    base_rate_proxy = _v1_rate_proxy(
        pressure=FAB_BASE_RECIPE["pressure"],
        source_power=FAB_BASE_RECIPE["source_power"],
        bias=FAB_BASE_RECIPE["bias"],
        cl2_flow=FAB_BASE_RECIPE["cl2_flow"],
        hbr_flow=FAB_BASE_RECIPE["hbr_flow"],
        o2_flow=FAB_BASE_RECIPE["o2_flow"],
    )

    # Search space fixed BEFORE seeing the result.
    pressures = [35.0, 40.0, 45.0, 50.0]
    source_powers = [700.0, 750.0, 800.0, 850.0, 880.0]
    biases = [155.0, 170.0, 185.0]

    reactive_total = 138.0
    hbr_ratios = [0.82, 0.85, 0.87, 0.90]

    # Practical coarse search: 5% intervals.
    time_ratios = [
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        1.00,
    ]

    candidates = []

    for pressure in pressures:
        for source_power in source_powers:
            for bias in biases:
                for hbr_ratio in hbr_ratios:
                    hbr_flow = reactive_total * hbr_ratio
                    cl2_flow = reactive_total - hbr_flow
                    o2_flow = 3.0

                    candidate_rate_proxy = _v1_rate_proxy(
                        pressure=pressure,
                        source_power=source_power,
                        bias=bias,
                        cl2_flow=cl2_flow,
                        hbr_flow=hbr_flow,
                        o2_flow=o2_flow,
                    )

                    relative_etch_rate = (
                        candidate_rate_proxy
                        / base_rate_proxy
                    )

                    profile_score = (
                        literature_profile_score(
                            pressure=pressure,
                            source_power=source_power,
                            bias=bias,
                            cl2_flow=cl2_flow,
                            hbr_flow=hbr_flow,
                            o2_flow=o2_flow,
                        )
                    )

                    # Hard screening rather than arbitrary weighted penalty.
                    if profile_score < 0.80:
                        continue

                    recipe_distance = (
                        recipe_distance_from_fab(
                            pressure=pressure,
                            source_power=source_power,
                            bias=bias,
                            cl2_flow=cl2_flow,
                            hbr_flow=hbr_flow,
                        )
                    )

                    for time_ratio in time_ratios:
                        predicted_depth = (
                            FAB_BASE_TOTAL_DEPTH_NM
                            * relative_etch_rate
                            * time_ratio
                        )

                        error_nm = abs(
                            predicted_depth
                            - target_depth_nm
                        )

                        error_pct = (
                            error_nm
                            / target_depth_nm
                            * 100.0
                        )

                        candidates.append(
                            {
                                "Pressure (mTorr)": pressure,
                                "Source (W)": source_power,
                                "Bias (V)": bias,
                                "Cl2 (sccm)": round(
                                    cl2_flow,
                                    1,
                                ),
                                "HBr (sccm)": round(
                                    hbr_flow,
                                    1,
                                ),
                                "O2 (sccm)": o2_flow,
                                "Time Ratio": time_ratio,
                                "Relative Etch Rate": (
                                    relative_etch_rate
                                ),
                                "Predicted Depth (nm)": (
                                    predicted_depth
                                ),
                                "Depth Error (nm)": error_nm,
                                "Depth Error (%)": error_pct,
                                "Profile Consistency": (
                                    profile_score
                                ),
                                "Recipe Distance": (
                                    recipe_distance
                                ),
                            }
                        )

    # Lexicographic engineering ranking:
    # depth spec first, profile direction second,
    # minimal recipe change third.
    candidates.sort(
        key=lambda x: (
            x["Depth Error (%)"],
            -x["Profile Consistency"],
            x["Recipe Distance"],
        )
    )

    output = []

    for item in candidates[:top_n]:
        output.append(
            {
                "Pressure (mTorr)": round(
                    item["Pressure (mTorr)"],
                    1,
                ),
                "Source (W)": round(
                    item["Source (W)"],
                    1,
                ),
                "Bias (V)": round(
                    item["Bias (V)"],
                    1,
                ),
                "Cl2 (sccm)": item["Cl2 (sccm)"],
                "HBr (sccm)": item["HBr (sccm)"],
                "O2 (sccm)": item["O2 (sccm)"],
                "Time Ratio": round(
                    item["Time Ratio"],
                    2,
                ),
                "Relative Etch Rate (%)": round(
                    item["Relative Etch Rate"]
                    * 100.0,
                    1,
                ),
                "Predicted Depth (nm)": round(
                    item["Predicted Depth (nm)"],
                    1,
                ),
                "Depth Error (nm)": round(
                    item["Depth Error (nm)"],
                    1,
                ),
                "Depth Error (%)": round(
                    item["Depth Error (%)"],
                    2,
                ),
                "Profile Consistency": round(
                    item["Profile Consistency"],
                    3,
                ),
                "Recipe Distance": round(
                    item["Recipe Distance"],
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
                "crystalline Si high-density plasma etch: "
                "source/bias/pressure etch-rate direction, "
                "HBr profile tendency"
            ),
        },
        {
            "paper": (
                "Lee et al., JVST A 15(3), "
                "573-578 (1997)"
            ),
            "doi": "10.1116/1.580686",
            "used_for": (
                "Si trench Cl2/HBr etch: "
                "power/bias etch-rate direction and "
                "gas-composition profile tendency"
            ),
        },
    ]
