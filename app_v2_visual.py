import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from etch_model import predict_etch
from literature_model import (
    literature_summary,
    rank_candidate_recipes,
)


TARGET_ETCH_DEPTH_NM = 760.0
SEM_OVERETCH_NM = 298.0
SEM_TOTAL_DEPTH_NM = 1058.0
PROTECTED_REGION_LOSS_NM = 165.0
REFERENCE_TOP_CD_NM = 95.0


st.set_page_config(
    page_title="Etch Process Simulator V2",
    page_icon="⚙️",
    layout="wide",
)

st.title("반도체 식각 공정 시뮬레이터 V2")

st.warning(
    "정량 Over-etch는 기존 V1 반경험식 모델을 사용하고, "
    "논문은 변수 영향 방향과 후보 Recipe의 Profile consistency를 "
    "제약하는 데 사용합니다."
)


def process_inputs(prefix=""):
    c1, c2 = st.columns(2)

    with c1:
        pressure = st.slider(
            "Pressure (mTorr)",
            1,
            100,
            50,
            key=f"{prefix}_pressure",
        )
        source_power = st.slider(
            "Source Power (W)",
            100,
            1200,
            880,
            10,
            key=f"{prefix}_source",
        )
        bias = st.slider(
            "Bias (V)",
            0,
            300,
            155,
            5,
            key=f"{prefix}_bias",
        )
        etch_time = st.slider(
            "Simulation Time (min)",
            0.1,
            10.0,
            1.0,
            0.1,
            key=f"{prefix}_time",
        )

    with c2:
        cl2_flow = st.number_input(
            "Cl2 Flow (sccm)",
            min_value=0.0,
            max_value=300.0,
            value=18.0,
            step=1.0,
            key=f"{prefix}_cl2",
        )
        hbr_flow = st.number_input(
            "HBr Flow (sccm)",
            min_value=0.0,
            max_value=300.0,
            value=120.0,
            step=1.0,
            key=f"{prefix}_hbr",
        )
        o2_flow = st.number_input(
            "O2 Flow (sccm)",
            min_value=0.0,
            max_value=100.0,
            value=3.0,
            step=1.0,
            key=f"{prefix}_o2",
        )

    return {
        "pressure": pressure,
        "source_power": source_power,
        "bias": bias,
        "etch_time": etch_time,
        "cl2_flow": cl2_flow,
        "hbr_flow": hbr_flow,
        "o2_flow": o2_flow,
    }


tab1, tab2, tab3 = st.tabs(
    [
        "① FAB / V1 검증",
        "② 논문 제약 후보 Recipe",
        "③ 근거 / 한계",
    ]
)


with tab1:
    st.header("FAB 기준점과 기존 V1")

    p = process_inputs("forward")
    result = predict_etch(**p)

    predicted_overetch = result.etch_depth
    predicted_total = (
        TARGET_ETCH_DEPTH_NM
        + predicted_overetch
    )

    error = (
        abs(
            predicted_overetch
            - SEM_OVERETCH_NM
        )
        / SEM_OVERETCH_NM
        * 100.0
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Target Depth",
        "760 nm",
    )
    m2.metric(
        "SEM Over-etch",
        "298 nm",
    )
    m3.metric(
        "V1 Pred. Over-etch",
        f"{predicted_overetch:.1f} nm",
    )
    m4.metric(
        "Difference",
        f"{error:.1f}%",
    )

    st.write(
        {
            "SEM total depth": "1058 nm",
            "V1 predicted total depth": (
                f"{predicted_total:.1f} nm"
            ),
            "protected-region Si loss": (
                "165 nm"
            ),
            "V1 angle": (
                f"{result.sidewall_angle:.1f}° "
                "(provisional)"
            ),
        }
    )

    st.info(
        "4.7%는 초기 V1이 실제 Over-etch 298 nm에 대해 "
        "312 nm 수준을 예측했을 때의 차이입니다. "
        "이 값은 literature model의 독립 검증 결과가 아닙니다."
    )


with tab2:
    st.header("논문 제약을 적용한 후보 Recipe")

    st.write(
        "기존 V1의 Over-etch 예측값에 "
        "crystalline-Si / Si-trench 논문의 변수 방향성을 "
        "제약조건으로 추가해 후속 실험 후보를 순위화합니다."
    )

    if st.button(
        "후보 Recipe 탐색",
        type="primary",
    ):
        candidates = rank_candidate_recipes(
            target_depth_nm=760.0,
            top_n=10,
        )

        df = pd.DataFrame(candidates)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

        best = candidates[0]

        st.success(
            "현재 모델+문헌 제약의 1순위 후속 실험 후보: "
            f"{best['Pressure (mTorr)']} mTorr / "
            f"{best['Source (W)']} W / "
            f"{best['Bias (V)']} V / "
            f"Cl2 {best['Cl2 (sccm)']} / "
            f"HBr {best['HBr (sccm)']} / "
            f"O2 {best['O2 (sccm)']} sccm. "
            f"V1 예상 Over-etch "
            f"{best['V1 Pred. Over-etch (nm)']} nm."
        )

        st.warning(
            "이 값은 실제 장비의 최적 Recipe가 아닙니다. "
            "기존 모델에서 Over-etch를 줄이면서, "
            "논문에서 확인된 profile 방향성을 벗어나지 않도록 "
            "선정한 '후속 검증 후보'입니다."
        )


with tab3:
    st.header("논문 근거")

    for item in literature_summary():
        st.markdown(
            f"**{item['paper']}**  \n"
            f"DOI: `{item['doi']}`  \n"
            f"사용: {item['used_for']}"
        )

    st.subheader("현재 모델에서 논문을 쓰는 방식")

    st.markdown(
        """
1. **논문의 절대 Recipe 숫자를 복사하지 않음**
2. V1의 FAB-anchored Over-etch 예측은 그대로 유지
3. 논문에서 직접 확인되는 **증가/감소 방향과 Profile 경향**만 후보 탐색에 적용
4. 후보는 실제 최적 Recipe가 아니라 **후속 실험·SEM 검증 대상**
        """
    )

    st.subheader("고도화")

    st.markdown(
        """
- 추가 FAB Recipe + SEM Depth/CD/Profile 확보
- 논문 원문 표의 정량 데이터까지 확보 후 regression 재구축
- PR/mask 조건과 선택비 추가
- Chamber 상태 / ARDE / loading 추가
- calibration용 Recipe와 validation용 Recipe 분리
        """
    )
