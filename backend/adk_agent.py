import os
import sys
import json
import time
import itertools
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.mcp_tool.mcp_toolset import MCPToolset, StdioConnectionParams
from mcp import StdioServerParameters
from google.genai import types

load_dotenv()

base_dir = os.path.dirname(os.path.abspath(__file__))
mcp_server_script = os.path.join(base_dir, "mcp_server.py")


class ADKEnergyAgent:
    def __init__(self):
        self.app_name = "korea_grid_adk_mcp_app"
        self.session_service = InMemorySessionService()

        self.model_pool = [
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash",
        ]
        self._model_cycle = itertools.cycle(self.model_pool)

        self.mcp_toolset = MCPToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=sys.executable,
                    args=[mcp_server_script],
                    cwd=base_dir,
                    env=os.environ.copy(),
                )
            )
        )

        self.system_instruction = (
            "당신은 전력거래소 및 에너지 공기업의 AI 전력수요 리스크 분석 에이전트입니다. "
            "반드시 먼저 MCP 도구 `predict_and_detect_ood`를 호출하여 수요 예측치와 OOD 여부를 확인하세요. "
            "(자연어에 시간/월 정보가 없으면 피크 시간대인 hour=14, 폭염 시 month=8, 한파 시 month=1을 추론해 넣으세요.) "
            "그 후 is_ood가 True이거나 매뉴얼 근거가 필요하면 반드시 MCP 도구 `search_manual`을 호출해 대응 기준을 조회하세요. "
            "최종 답변은 [1. 수요 예측 결과], [2. OOD 분포 이탈 진단], [3. 매뉴얼 기반 대응 권고] 형식으로 명확하고 전문적인 한국어 리포트를 작성하세요."
        )

    def _create_runner(self, model_name: str) -> Runner:
        agent = LlmAgent(
            name="grid_risk_adk_agent",
            model=model_name,
            description="MCP 도구 기반 전력 수요 예측, OOD 판별 및 매뉴얼 RAG 진단 에이전트",
            instruction=self.system_instruction,
            tools=[self.mcp_toolset],
        )
        return Runner(
            agent=agent,
            app_name=self.app_name,
            session_service=self.session_service,
        )

    async def analyze(self, user_query: str, user_id: str = "grid_operator") -> dict:
        state = {
            "prediction": 0.0,
            "is_ood": False,
            "ood_reason": "분석 미수행",
            "retrieved_docs": [],
            "report": "",
            "architecture": "Google ADK + MCP",
        }

        start_model = next(self._model_cycle)
        start_idx = self.model_pool.index(start_model)
        ordered_models = self.model_pool[start_idx:] + self.model_pool[:start_idx]

        last_error = None
        for model_name in ordered_models:
            try:
                print(f"[ADKEnergyAgent] Attempting model via MCP: {model_name}")
                runner = self._create_runner(model_name)
                session = await self.session_service.create_session(
                    app_name=self.app_name,
                    user_id=user_id,
                )
                user_message = types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_query)],
                )

                final_text_parts = []
                async for event in runner.run_async(
                    user_id=user_id,
                    session_id=session.id,
                    new_message=user_message,
                ):
                    if not (hasattr(event, "content") and event.content and event.content.parts):
                        continue

                    for part in event.content.parts:
                        fn_resp = getattr(part, "function_response", None)
                        if fn_resp:
                            resp_data = fn_resp.response

                            if isinstance(resp_data, dict) and "content" in resp_data and isinstance(resp_data["content"], list):
                                text_chunks = []
                                for item in resp_data["content"]:
                                    if isinstance(item, dict) and "text" in item:
                                        text_chunks.append(item["text"])
                                    elif hasattr(item, "text"):
                                        text_chunks.append(item.text)
                                if text_chunks:
                                    resp_data = text_chunks[0] if len(text_chunks) == 1 else text_chunks

                            if isinstance(resp_data, dict) and "result" in resp_data:
                                resp_data = resp_data["result"]

                            if isinstance(resp_data, str):
                                try:
                                    resp_data = json.loads(resp_data)
                                except Exception:
                                    pass

                            if fn_resp.name == "predict_and_detect_ood" and isinstance(resp_data, dict):
                                state["prediction"] = resp_data.get("prediction_value", 0.0)
                                state["is_ood"] = resp_data.get("is_ood", False)
                                state["ood_reason"] = resp_data.get("ood_reason", "")
                            elif fn_resp.name == "search_manual":
                                if isinstance(resp_data, list):
                                    parsed_docs = []
                                    for d in resp_data:
                                        if isinstance(d, dict) and "text" in d:
                                            parsed_docs.append(d["text"])
                                        else:
                                            parsed_docs.append(str(d))
                                    state["retrieved_docs"] = parsed_docs
                                elif isinstance(resp_data, str):
                                    state["retrieved_docs"] = [resp_data]

                    if event.is_final_response():
                        for part in event.content.parts:
                            if getattr(part, "text", None):
                                final_text_parts.append(part.text)

                state["report"] = "".join(final_text_parts) or "리포트 생성 결과가 비어 있습니다."
                return state

            except Exception as e:
                last_error = e
                err_str = str(e)
                print(f"[ADKEnergyAgent] Model {model_name} failed: {err_str[:120]}")
                if any(k in err_str for k in ["429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404", "NOT_FOUND"]):
                    time.sleep(0.5)
                    continue
                raise e

        raise last_error