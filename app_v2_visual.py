import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from etch_model import predict_etch
from literature_model import literature_profile_score


# ============================================================
# FAB anchor / target
# ============================================================
TARGET_DEPTH_NM = 760.0
TARGET_TOP_CD_NM = 95.0

FAB_TOTAL_DEPTH_NM = 1058.0
FAB_OVERETCH_NM = FAB_TOTAL_DEPTH_NM - TARGET_DEPTH_NM
PROTECTED_SI_LOSS_NM = 165.0

BASE_RECIPE = {
    "pressure": 50.0,
    "source_power": 880.0,
    "bias": 155.0,
    "etch_time": 1.0,
    "cl2_flow": 18.0,
    "hbr_flow": 120.0,
    "o2_flow": 3.0,
}


st.set_page_config(
    page_title="Etch Process Simulator V2",
    page_icon="⚙️",
    layout="wide",
)

st.title("반도체 식각 공정 시뮬레이터 V2")

st.info(
    "실제 FAB 결과 1058 nm를 calibration 기준점으로 사용하고, "
    "반경험식 모델은 Recipe 변화에 따른 상대 식각률을 계산합니다. "
    "사용자가 공정조건과 상대 Etch Time을 직접 변경해 "
    "목표 760 nm와의 차이를 비교할 수 있습니다."
)


# ============================================================
# Helpers
# ============================================================
def rate_proxy(recipe):
    """
    Existing V1 semi-empirical model is used only as a relative
    etch-rate proxy.

    etch_time=1.0 is intentionally fixed here.
    """
    result = predict_etch(
        pressure=recipe["pressure"],
        source_power=recipe["source_power"],
        bias=recipe["bias"],
        etch_time=1.0,
        cl2_flow=recipe["cl2_flow"],
        hbr_flow=recipe["hbr_flow"],
        o2_flow=recipe["o2_flow"],
    )
    return float(result.etch_depth), result


BASE_RATE_PROXY, BASE_V1_RESULT = rate_proxy(BASE_RECIPE)


def predict_candidate(recipe, time_ratio):
    candidate_rate_proxy, v1_result = rate_proxy(recipe)

    relative_rate = candidate_rate_proxy / BASE_RATE_PROXY

    predicted_total_depth = (
        FAB_TOTAL_DEPTH_NM
        * relative_rate
        * time_ratio
    )

    depth_error_nm = (
        predicted_total_depth
        - TARGET_DEPTH_NM
    )
    abs_error_nm = abs(depth_error_nm)

    target_error_pct = (
        abs_error_nm / TARGET_DEPTH_NM * 100.0
    )

    baseline_abs_error = abs(
        FAB_TOTAL_DEPTH_NM - TARGET_DEPTH_NM
    )

    target_error_improvement_pct = (
        (
            baseline_abs_error - abs_error_nm
        )
        / baseline_abs_error
        * 100.0
    )

    profile_score = literature_profile_score(
        pressure=recipe["pressure"],
        source_power=recipe["source_power"],
        bias=recipe["bias"],
        cl2_flow=recipe["cl2_flow"],
        hbr_flow=recipe["hbr_flow"],
        o2_flow=recipe["o2_flow"],
    )

    return {
        "relative_rate": relative_rate,
        "predicted_total_depth": predicted_total_depth,
        "depth_error_nm": depth_error_nm,
        "abs_error_nm": abs_error_nm,
        "target_error_pct": target_error_pct,
        "target_error_improvement_pct": (
            target_error_improvement_pct
        ),
        "profile_score": profile_score,
        "v1_anisotropy": float(v1_result.anisotropy),
        "v1_angle": float(v1_result.sidewall_angle),
    }


def draw_depth_comparison(predicted_depth):
    fig, ax = plt.subplots(figsize=(8, 4.3))

    labels = [
        "Target",
        "FAB actual",
        "Candidate",
    ]
    values = [
        TARGET_DEPTH_NM,
        FAB_TOTAL_DEPTH_NM,
        predicted_depth,
    ]

    bars = ax.bar(labels, values)

    ax.axhline(
        TARGET_DEPTH_NM,
        linestyle="--",
        linewidth=1.5,
        label="Target 760 nm",
    )

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 15,
            f"{value:.1f} nm",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_ylabel("Total etch depth (nm)")
    ax.set_ylim(
        0,
        max(FAB_TOTAL_DEPTH_NM, predicted_depth) * 1.18,
    )
    ax.set_title("Target vs FAB vs Candidate")
    ax.legend()
    fig.tight_layout()

    return fig


def draw_profile_schematic(predicted_depth):
    """
    Schematic only.
    Horizontal geometry is not a quantitative CD prediction.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.8))

    target_bottom = -TARGET_DEPTH_NM
    fab_bottom = -FAB_TOTAL_DEPTH_NM
    candidate_bottom = -predicted_depth

    # surface
    ax.axhline(
        0,
        linestyle=":",
        linewidth=1.2,
        label="Original Si surface",
    )

    # target trench
    ax.plot(
        [-1, -1],
        [0, target_bottom],
        linestyle="--",
        linewidth=2,
    )
    ax.plot(
        [1, 1],
        [0, target_bottom],
        linestyle="--",
        linewidth=2,
    )
    ax.plot(
        [-1, 1],
        [target_bottom, target_bottom],
        linestyle="--",
        linewidth=2,
        label="Target 760 nm",
    )

    # FAB bottom
    ax.plot(
        [-0.9, 0.9],
        [fab_bottom, fab_bottom],
        linewidth=2.5,
        label="FAB 1058 nm",
    )

    # candidate bottom
    ax.plot(
        [-0.75, 0.75],
        [candidate_bottom, candidate_bottom],
        linestyle="-.",
        linewidth=2.5,
        label=f"Candidate {predicted_depth:.1f} nm",
    )

    ax.set_xlim(-2, 2)
    ax.set_ylim(
        min(fab_bottom, candidate_bottom) - 120,
        120,
    )
    ax.set_xticks([])
    ax.set_ylabel("Depth from original surface (nm)")
    ax.set_title("Depth comparison schematic")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(loc="lower left")

    ax.text(
        0.5,
        -0.08,
        "Schematic only: horizontal width is not a quantitative CD prediction",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
    )

    fig.tight_layout()

    return fig


# ============================================================
# Tabs
# ============================================================
tab1, tab2, tab3 = st.tabs(
    [
        "① FAB 기준점",
        "② Recipe 직접 변경",
        "③ 모델 근거 / 한계",
    ]
)


# ============================================================
# TAB 1
# ============================================================
with tab1:
    st.header("실제 FAB 기준점")

    a, b, c, d = st.columns(4)

    a.metric(
        "Target Depth",
        "760 nm",
    )
    b.metric(
        "SEM Total Depth",
        "1058 nm",
    )
    c.metric(
        "Over-etch",
        "298 nm",
    )
    d.metric(
        "Target 대비 과식각",
        f"{FAB_OVERETCH_NM / TARGET_DEPTH_NM * 100:.1f}%",
    )

    st.subheader("기준 Recipe")

    base_df = pd.DataFrame(
        [
            {
                "Pressure (mTorr)": 50,
                "Source (W)": 880,
                "Bias (V)": 155,
                "Cl2 (sccm)": 18,
                "HBr (sccm)": 120,
                "O2 (sccm)": 3,
                "Top CD (nm)": 95,
                "Protected Si loss (nm)": 165,
            }
        ]
    )

    st.dataframe(
        base_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "V1 기준조건 출력은 절대 FAB 깊이가 아니라 "
        "후보 Recipe와의 상대 식각률 비교 기준으로만 사용합니다."
    )


# ============================================================
# TAB 2
# ============================================================
with tab2:
    st.header("공정조건 직접 변경")

    st.write(
        "공정 메커니즘을 근거로 Recipe를 직접 변경하고, "
        "기준 FAB 대비 식각률 변화와 목표 760 nm와의 차이를 확인합니다."
    )

    left, right = st.columns(2)

    with left:
        pressure = st.slider(
            "Pressure (mTorr)",
            min_value=20,
            max_value=80,
            value=50,
            step=5,
        )

        source_power = st.slider(
            "Source Power (W)",
            min_value=600,
            max_value=1000,
            value=880,
            step=10,
        )

        bias = st.slider(
            "Bias (V)",
            min_value=100,
            max_value=220,
            value=155,
            step=5,
        )

        time_ratio = st.slider(
            "Etch Time (% of baseline)",
            min_value=60,
            max_value=110,
            value=100,
            step=5,
        ) / 100.0

    with right:
        cl2_flow = st.number_input(
            "Cl2 Flow (sccm)",
            min_value=0.0,
            max_value=200.0,
            value=18.0,
            step=1.0,
        )

        hbr_flow = st.number_input(
            "HBr Flow (sccm)",
            min_value=0.0,
            max_value=200.0,
            value=120.0,
            step=1.0,
        )

        o2_flow = st.number_input(
            "O2 Flow (sccm)",
            min_value=0.0,
            max_value=30.0,
            value=3.0,
            step=0.5,
        )

    candidate_recipe = {
        "pressure": float(pressure),
        "source_power": float(source_power),
        "bias": float(bias),
        "cl2_flow": float(cl2_flow),
        "hbr_flow": float(hbr_flow),
        "o2_flow": float(o2_flow),
    }

    result = predict_candidate(
        candidate_recipe,
        time_ratio,
    )

    st.divider()

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Relative Etch Rate",
        f"{result['relative_rate'] * 100:.1f}%",
        delta=(
            f"{(result['relative_rate'] - 1) * 100:+.1f}%"
            " vs FAB recipe"
        ),
    )

    m2.metric(
        "Predicted Total Depth",
        f"{result['predicted_total_depth']:.1f} nm",
    )

    signed_error = result["depth_error_nm"]

    if signed_error > 0:
        error_text = f"+{signed_error:.1f} nm over"
    elif signed_error < 0:
        error_text = f"{signed_error:.1f} nm under"
    else:
        error_text = "0.0 nm"

    m3.metric(
        "Target Difference",
        error_text,
        delta=f"{result['target_error_pct']:.2f}%",
        delta_color="off",
    )

    m4.metric(
        "FAB 대비 목표오차 개선",
        f"{result['target_error_improvement_pct']:.1f}%",
    )

    c1, c2 = st.columns(2)

    with c1:
        fig = draw_depth_comparison(
            result["predicted_total_depth"]
        )
        st.pyplot(
            fig,
            use_container_width=True,
        )
        plt.close(fig)

    with c2:
        fig = draw_profile_schematic(
            result["predicted_total_depth"]
        )
        st.pyplot(
            fig,
            use_container_width=True,
        )
        plt.close(fig)

    st.subheader("Profile 방향성 확인")

    p1, p2, p3 = st.columns(3)

    p1.metric(
        "Literature Consistency",
        f"{result['profile_score']:.3f}",
    )
    p2.metric(
        "V1 Anisotropy Reference",
        f"{result['v1_anisotropy']:.3f}",
    )
    p3.metric(
        "V1 Angle Reference",
        f"{result['v1_angle']:.1f}°",
    )

    st.warning(
        "Depth는 실제 FAB 1058 nm를 기준점으로 한 반경험식 상대 예측입니다. "
        "Literature Consistency와 V1 angle/anisotropy는 Profile 방향성 확인용이며 "
        "실제 SEM Profile의 정량 예측 정확도를 의미하지 않습니다."
    )


# ============================================================
# TAB 3
# ============================================================
with tab3:
    st.header("모델 근거와 한계")

    st.markdown(
        """
**모델 구조**

1. 실제 FAB 기준 Recipe의 SEM Total Depth 1058 nm를 calibration anchor로 사용합니다.
2. 기존 V1 반경험식 모델로 후보 Recipe와 기준 Recipe의 상대 Etch Rate를 계산합니다.
3. 사용자가 설정한 상대 Etch Time을 적용해 후보 Total Depth를 계산합니다.
4. 목표 760 nm와의 Depth Error를 즉시 비교합니다.
5. 고밀도 플라즈마 Si 식각 연구에서 확인한 Cl₂/HBr, Source, Bias, Pressure의 Profile 방향성은 screening 지표로만 사용합니다.

**현재 한계**

- 단일 FAB Recipe를 기준으로 calibration했습니다.
- 실제 Etch Time의 절대값보다 기준 대비 상대시간을 사용합니다.
- CD 95 nm와 Sidewall Profile을 정량적으로 직접 예측하지는 못합니다.
- Chamber condition, mask selectivity, ARDE, loading effect는 아직 반영하지 않았습니다.
- 따라서 현재 결과는 후속 FAB 실험조건을 좁히기 위한 semi-empirical prediction입니다.

**검증 계획**

추가 Recipe의 SEM Depth, CD, Profile을 확보해 calibration 조건과 validation 조건을 분리하고, 독립 Recipe에서 예측값과 실측값의 오차를 평가해 반경험식 계수를 재보정합니다.
        """
    )
