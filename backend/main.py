import logging
import os
import re
from datetime import date
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator
from adk_agent import ADKEnergyAgent

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("security")

IS_PROD = os.getenv("ENV", "production").lower() == "production"

app = FastAPI(
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
)

# 운영 도메인으로 CORS 출처 제한
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://32.236.85.238.sslip.io"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {repr(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "요청을 처리하는 중 서버 내부 오류가 발생했습니다."},
    )


base_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(base_dir, "energy_model.pkl")
data_path = os.path.join(base_dir, "energy_data.csv")

try:
    model = joblib.load(model_path)
except Exception as e:
    logger.error(f"Failed to load energy model: {repr(e)}")
    model = None

try:
    df_history = pd.read_csv(data_path)
except Exception as e:
    logger.error(f"Failed to load history CSV: {repr(e)}")
    df_history = pd.DataFrame()

agent = None
if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
    try:
        agent = ADKEnergyAgent()
    except Exception as e:
        logger.error(f"Failed to initialize ADK Agent: {repr(e)}")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(..., ge=-50.0, le=60.0)
    humidity: float = Field(..., ge=0.0, le=100.0)
    hour: int = Field(..., ge=0, le=23)
    month: int = Field(..., ge=1, le=12)
    is_weekend: int = Field(..., ge=0, le=1)
    is_holiday: int = Field(..., ge=0, le=1)


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=300)

    @field_validator("query")
    @classmethod
    def sanitize_query(cls, v: str) -> str:
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", v).strip()
        if not cleaned:
            raise ValueError("유효한 질의 내용을 입력해 주세요.")
        return cleaned


@app.get("/history")
def get_history(target_date: date = Query(default=date(2025, 8, 5))):
    if df_history.empty:
        return []
    target_str = target_date.isoformat()
    ts_col = "timestamp" if "timestamp" in df_history.columns else df_history.columns[0]
    filtered = df_history[df_history[ts_col].astype(str).str.startswith(target_str)].copy()
    if filtered.empty:
        return []

    records = []
    for _, row in filtered.iterrows():
        records.append({
            "timestamp": str(row[ts_col]),
            "usage": float(row.get("usage", row.get("demand", 0))),
            "temperature": float(row.get("temperature", 0)),
            "humidity": float(row.get("humidity", 0)),
            "hour": int(row.get("hour", 0)),
            "month": int(row.get("month", 1)),
        })
    return records


@app.post("/predict")
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="예측 모델이 로드되지 않아 일시적으로 예측을 수행할 수 없습니다.",
        )
    try:
        input_data = pd.DataFrame(
            [[request.temperature, request.humidity, request.hour, request.month, request.is_weekend, request.is_holiday]],
            columns=["temperature", "humidity", "hour", "month", "is_weekend", "is_holiday"],
        )
        prediction = float(model.predict(input_data)[0])
        if prediction <= 0:
            raise ValueError("Invalid non-positive prediction output")
        return {"prediction": round(prediction, 2)}
    except Exception as e:
        logger.error(f"Prediction error: {repr(e)}")
        raise HTTPException(
            status_code=503,
            detail="예측 연산 처리 중 오류가 발생하여 결과를 반환할 수 없습니다.",
        )


@app.post("/api/agent/analyze")
async def analyze_agent(request: AgentRequest):
    global agent
    if agent is None:
        if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            try:
                agent = ADKEnergyAgent()
            except Exception as e:
                logger.error(f"Agent re-init error: {repr(e)}")
                raise HTTPException(status_code=503, detail="AI 에이전트 초기화에 실패했습니다.")
        else:
            raise HTTPException(status_code=503, detail="AI 에이전트 서비스가 구성되지 않았습니다.")
    try:
        return await agent.analyze(request.query)
    except Exception as e:
        logger.error(f"Agent analyze error: {repr(e)}")
        raise HTTPException(status_code=503, detail="AI 리스크 진단 응답 생성 중 일시적인 오류가 발생했습니다.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
