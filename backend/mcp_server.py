import os
import joblib
import pandas as pd
from mcp.server.fastmcp import FastMCP
from rag_engine import RAGEngine

mcp = FastMCP("Korea-Grid-Demand-MCP")

base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "energy_model.pkl")

model = joblib.load(model_path) if os.path.exists(model_path) else None
rag_engine = RAGEngine()

TEMP_MIN = -7.4
TEMP_MAX = 32.5
HUMI_MIN = 27.4
HUMI_MAX = 96.0


@mcp.tool()
def predict_and_detect_ood(
    temperature: float,
    humidity: float,
    hour: int = 14,
    month: int = 8,
    is_weekend: int = 0,
    is_holiday: int = 0,
) -> dict:
    """
    기상(기온, 습도) 및 시간/달력 피처를 받아 전국 전력 수요(MW)를 예측하고
    학습 데이터 백분위수(-7.4~32.5°C, 27.4~96.0%) 기반 OOD 분포 이탈 여부를 판별합니다.
    """
    is_ood = False
    reasons = []

    if temperature < TEMP_MIN:
        is_ood = True
        reasons.append(f"기온({temperature}°C)이 학습 데이터 하한({TEMP_MIN}°C) 미만 — 극단적 한파 OOD")
    elif temperature > TEMP_MAX:
        is_ood = True
        reasons.append(f"기온({temperature}°C)이 학습 데이터 상한({TEMP_MAX}°C) 초과 — 극단적 폭염 OOD")

    if humidity < HUMI_MIN or humidity > HUMI_MAX:
        is_ood = True
        reasons.append(f"습도({humidity}%)가 정상 분포 범위({HUMI_MIN}%~{HUMI_MAX}%) 이탈")

    prediction_value = 0.0
    if model is not None:
        input_df = pd.DataFrame(
            [[temperature, humidity, hour, month, is_weekend, is_holiday]],
            columns=["temperature", "humidity", "hour", "month", "is_weekend", "is_holiday"],
        )
        prediction_value = round(float(model.predict(input_df)[0]), 2)

    return {
        "prediction_value": prediction_value,
        "is_ood": is_ood,
        "ood_reason": "; ".join(reasons) if is_ood else "학습 데이터 정상 분포 범위 내(In-Distribution)",
    }


@mcp.tool()
def search_manual(query: str) -> list[str]:
    """
    전력거래소 경보 기준 및 폭염/한파 대응 매뉴얼(RAG)에서 관련 근거 문서를 검색합니다.
    """
    return rag_engine.search(query, k=3)


if __name__ == "__main__":
    mcp.run(transport="stdio")