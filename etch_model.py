from dataclasses import dataclass


REFERENCE_RECIPE = {
    "pressure": 50.0,
    "source_power": 880.0,
    "bias": 155.0,
    "cl2_flow": 18.0,
    "hbr_flow": 120.0,
    "o2_flow": 3.0,
    "etch_rate": 312.0,
    "sidewall_angle": 77.0,
}


@dataclass
class EtchResult:
    etch_rate: float
    etch_depth: float
    sidewall_angle: float
    anisotropy: float


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def predict_etch(
    pressure,
    source_power,
    bias,
    etch_time,
    cl2_flow,
    hbr_flow,
    o2_flow,
):
    total_flow = cl2_flow + hbr_flow + o2_flow

    if total_flow <= 0:
        return EtchResult(
            etch_rate=0.0,
            etch_depth=0.0,
            sidewall_angle=0.0,
            anisotropy=0.0,
        )

    cl2_ratio = cl2_flow / total_flow
    hbr_ratio = hbr_flow / total_flow
    o2_ratio = o2_flow / total_flow

    ref_total = (
        REFERENCE_RECIPE["cl2_flow"]
        + REFERENCE_RECIPE["hbr_flow"]
        + REFERENCE_RECIPE["o2_flow"]
    )

    ref_cl2_ratio = REFERENCE_RECIPE["cl2_flow"] / ref_total
    ref_hbr_ratio = REFERENCE_RECIPE["hbr_flow"] / ref_total
    ref_o2_ratio = REFERENCE_RECIPE["o2_flow"] / ref_total

    # Source Power 증가 → 플라즈마 밀도 및 반응종 생성 증가
    source_factor = (
        source_power / REFERENCE_RECIPE["source_power"]
    ) ** 0.45

    # Bias 증가 → 이온 충돌 에너지 및 수직 식각 성분 증가
    bias_factor = (
        max(bias, 1.0) / REFERENCE_RECIPE["bias"]
    ) ** 0.30

    # 기준 압력에서 멀어질수록 충돌·수송 조건 변화
    pressure_factor = 1.0 - (
        0.0025
        * abs(pressure - REFERENCE_RECIPE["pressure"])
    )
    pressure_factor = clamp(pressure_factor, 0.65, 1.10)

    # Cl₂는 화학 식각, HBr은 측벽 보호막 형성에 기여한다고 단순화
    gas_factor = (
        1.0
        + 1.8 * (cl2_ratio - ref_cl2_ratio)
        - 0.35 * (hbr_ratio - ref_hbr_ratio)
        - 1.5 * abs(o2_ratio - ref_o2_ratio)
    )
    gas_factor = clamp(gas_factor, 0.55, 1.45)

    etch_rate = (
        REFERENCE_RECIPE["etch_rate"]
        * source_factor
        * bias_factor
        * pressure_factor
        * gas_factor
    )

    etch_depth = etch_rate * etch_time

    anisotropy = (
        0.72
        + 0.18 * bias_factor
        + 0.12 * (hbr_ratio / ref_hbr_ratio)
        - 0.10 * (pressure / 100.0)
    )
    anisotropy = clamp(anisotropy, 0.50, 0.98)

    sidewall_angle = 55.0 + 25.0 * anisotropy
    sidewall_angle = clamp(sidewall_angle, 55.0, 89.0)

    return EtchResult(
        etch_rate=round(etch_rate, 1),
        etch_depth=round(etch_depth, 1),
        sidewall_angle=round(sidewall_angle, 1),
        anisotropy=round(anisotropy, 3),
    )


def calculate_error(predicted, measured):
    if measured <= 0:
        return 0.0

    return abs(predicted - measured) / measured * 100