# ⚡ National Energy Demand Intelligence Platform

> **지역별 전력 소비 비중 가중치 기반의 고정밀 전력 수요 예측 및 OOD 탐지·Google ADK·MCP 기반 RAG AI 리스크 진단 플랫폼**

한국전력거래소의 시간별 전국 전력수요 데이터(8,760시간)와 기상청 ASOS 전국 관측소 기상 데이터를 결합하여 시간별 전력 수요를 예측하고, 학습 분포를 벗어난 극단적 이상기후(OOD) 입력 시 전력수급 경보 매뉴얼을 기반으로 대응 리포트를 생성하는 풀스택 AI 시스템입니다.

- **Live Demo:** [https://32.236.85.238.sslip.io](https://32.236.85.238.sslip.io) *(AWS EC2 HTTPS 배포 중)*

---

## 🏗️ System Architecture

```text
[공공데이터 (전력거래소 수요 + 기상청 ASOS)]
       │
       ▼ (선형 보간 결측치 복원 · 17개 시·도 전력 소비 비중 가중 평균 · 공휴일 매핑)
[OOD Guardrail & Detector (1%·99% 백분위수 기준 분포 이탈 판별)]
       │
       ├── (정상 분포 범위 내) ──► [RandomForestRegressor (5-Fold CV 정확도 96.95% / MAE 1,906.74 MW)]
       │                                  │
       │                                  ▼
       │                         FastAPI (/predict, /history) ──► React + TypeScript 관제 대시보드
       │
       └── (분포 이탈 OOD 감지) ─► [Google ADK Agent (/api/agent/analyze)]
                                    ├─ 1단계: MCP Server (mcp_server.py) 분리 연동 (stdio / MCPToolset)
                                    ├─ 2단계: H2 섹션 청킹 기반 TF-IDF 로컬 RAG 매뉴얼 검색
                                    └─ 3단계: 라운드로빈 멀티 모델 풀 & 자동 폴백 리포트 생성
```

*(배포 인프라: AWS EC2 Ubuntu 환경에서 Docker Compose 및 Nginx 리버스 프록시를 통해 80/443번 포트(HTTPS 강제 리다이렉트) 단일 진입점으로 프론트엔드 정적 리소스 서빙 및 백엔드 API 라우팅 분리 구성)*

---

## ✨ Key Features

### 1. 도메인 가중치 기반 데이터 엔지니어링
- **지역 전력 소비 가중 평균 기온·습도 산출:** 전국 관측소 데이터의 단순 산술 평균 한계를 보완하기 위해, 17개 시·도별 실제 전력 소비 비중(경기 23.4%, 충남 10.2%, 서울 8.9% 등)을 관측소 ID에 매핑하여 가중 피처 생성
- **시계열 무결성 및 특수 공휴일 처리:** 선형 보간법(Linear Interpolation)으로 기상 결측치를 복원하고, 2025년 법정·대체공휴일 맵(Manual Holiday Map)을 통합하여 연휴 기간 수요 급감 오차 방어

### 2. OOD(분포 이탈) 탐지 & Google ADK·MCP 기반 AI 리스크 진단 에이전트
- **정량적 OOD 가드레일:** 트리 모델의 외삽(Extrapolation) 한계를 보완하기 위해 학습 데이터 1%·99% 백분위수 임계치(기온 -7.4°C ~ 32.5°C, 습도 27.4% ~ 96.0%)를 기준으로 극단적 폭염·한파 입력을 실시간 탐지
- **Google ADK + MCP 서버 디커플링 아키텍처 (v2.0 고도화):** 초기 단일 프로세스 내 직접 Function Calling 바인딩 구조에서 모델 재학습 및 OOD 임계치 갱신 시 에이전트 코드의 변경 파급을 차단하기 위해, 도메인 추론·OOD·RAG 도구를 독립된 **표준 MCP 서버(`mcp_server.py`)**로 분리하고 **Google ADK(`adk_agent.py`)** 에이전트가 `MCPToolset`으로 동적 바인딩하여 호출하는 구조로 리팩토링
- **2단계 Tool-Calling 및 문맥 보존형 한국어 RAG:** `predict_and_detect_ood` 실행 후 분포 이탈 감지 시 `search_manual`을 통해 H2(`##`) 섹션 단위로 청킹된 전력거래소 비상 매뉴얼(`char_wb` N-gram TF-IDF + 코사인 유사도)을 검색하여 근거 기반 대응 리포트 생성
- **고가용성 모델 폴백(Fallback):** `itertools.cycle` 기반 멀티 모델 순환 풀(`gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.1-flash-lite`)을 적용해 API Rate Limit(429) 및 일시적 장애(503) 자동 대응

### 3. 실시간 수요 시뮬레이션 대시보드
- 기온·습도·시간·월·주말·공휴일 조건 조정에 따른 실시간 전력 수요 예측 및 과거 일자별 24시간 수요 추이 시각화
- 자연어 질의 기반 AI 리스크 진단 에이전트 인터페이스 제공

---

## 📊 Model Performance Evolution

학습에 쓰지 않은 20% 자료로 채점한 결과입니다(8:2 분할, `random_state=42`). 입력 피처를 하나씩 늘리며 같은 조건으로 비교했습니다.

| 단계 | 입력 피처 | MAE | 정확도 (100−MAPE) |
| :--- | :--- | :--- | :--- |
| 1 | 가중 기온 + 시간 | 5,514 MW | 91.2% |
| 2 | + 주말 여부 | 3,813 MW | 93.9% |
| 3 | + 가중 습도, 월(계절성) | 2,382 MW | 96.1% |
| **4 (현재)** | **+ 공휴일 여부(`is_holiday`)** | **1,962 MW** | **96.8%** |

- **오차 감소:** 1단계 대비 MAE 약 64% 감소
- **5-Fold 교차 검증:** 평균 정확도 **96.95%** (표준편차 0.05%p), 평균 MAE 1,907 MW (`backend/cv_test.py`)
- **날짜 단위 검증:** 시간 단위로 섞어 나누면 앞뒤 시간이 학습 자료에 남습니다. 무작위로 고른 73일을 통째로 제외하고 채점하면 MAE 2,757 MW, 정확도 95.6%입니다.

---

## 🛠️ Tech Stack

- **Backend & ML:** Python, FastAPI, Pydantic, Uvicorn, Scikit-learn, Pandas, NumPy, Joblib
- **AI Agent & RAG:** Google ADK (`google-adk`), MCP (`mcp<2.0.0`, `FastMCP`), Google GenAI SDK (Gemini 3.x API, Function Calling), Scikit-learn TF-IDF (`char_wb`)
- **Frontend:** React 19, TypeScript, Vite, Recharts
- **Infra & Security:** AWS EC2 (Ubuntu), Docker, Docker Compose, Nginx (Reverse Proxy), Let's Encrypt (SSL/TLS)

---

## 🛡️ Security Hardening

**KISA Python / JavaScript 시큐어코딩 가이드(2023)**, **OWASP Top 10**, **OWASP API Security Top 10(2023)**, **OWASP LLM Top 10**을 기준으로 서비스 아키텍처에 해당하는 보안 약점을 식별하고 전 구간 하드닝을 적용했습니다.

| 보안 영역 | 적용 내용 | 검증 및 증빙 |
| :--- | :--- | :--- |
| **전송 구간 & 웹 헤더**<br>*(Nginx · Let's Encrypt)* | • HTTP(80)→HTTPS(443) 301 강제 리다이렉트 및 TLS 1.2/1.3 적용<br>• 6대 보안 헤더(HSTS `max-age=2592000`, CSP, X-Frame-Options, `nosniff`, Referrer-Policy, Permissions-Policy) 설정<br>• `server_tokens off`로 서버 버전 은닉 및 `client_max_body_size 1M` 제한 | • Qualys SSL Labs **A등급** (PQC 지원)<br>• SecurityHeaders **A+등급** |
| **API 입력 검증 & 접근통제**<br>*(FastAPI · Pydantic)* | • `PredictRequest` 물리적 경계값(`-50~60°C`, `0~100%`) 및 `AgentRequest` 길이(`1~300자`)·제어 문자 정규식 필터링<br>• `ConfigDict(extra="forbid")`로 미정의 필드 차단 및 `/history` `datetime.date` 타입 파싱<br>• 운영 환경 `/docs`, `/redoc`, `/openapi.json` 비활성화 및 CORS 허용 출처 도메인 고정 | • 비정상·초과 필드 요청 `422` 차단<br>• `/api/docs` 접근 `404` 차단 |
| **가용성 & 예외 마스킹**<br>*(Nginx · FastAPI)* | • Nginx `limit_req_zone` (`5r/s`, `burst=10`) 기반 IP별 요청 속도 제한 (OWASP API4 대응)<br>• 전역 예외 핸들러(`@app.exception_handler`)로 내부 트레이스백·`last_error` 노출 마스킹<br>• 모델·MCP 오류 또는 `0 MW` 이하 비정상 출력 시 오답 대신 `503 Service Unavailable` Fail-safe 반환 | • 연속 API 호출 초과 시 `429` 차단 확인 |
| **컨테이너 & 시크릿 격리**<br>*(Docker · Git)* | • `backend/Dockerfile` 비루트 사용자(`appuser`, UID 1000) 실행 전환<br>• 백엔드 외부 포트 제거(`expose: ["8000"]`) 및 SSL 인증서 볼륨 읽기 전용(`:ro`) 마운트<br>• `GEMINI_API_KEY` `.env` 분리 및 `.dockerignore`·`.gitignore` 등록 | • 컨테이너 `whoami` → `appuser` 확인<br>• Git 커밋 이력 전수 점검 시크릿 유출 0건 |
| **AI 에이전트 & RAG 보안**<br>*(ADK · MCP)* | • `ADKEnergyAgent` 시스템 프롬프트에 역할 변경·시스템 지침·환경변수 공개 거부 가드레일 명시 (OWASP LLM01 대응)<br>• MCP `stdio` 통신 타임아웃(`30.0s`) 설정으로 무한 대기 차단 및 RAG 경로(`docs/*.md`) 내부 고정 | • 프롬프트 인젝션 및 경로 순회 완화 |

---

## 🔧 Troubleshooting & Optimization

- **의존성 경량화 및 EC2 디스크·빌드 최적화:** 초기 프로토타이핑 단계에서 잔존하던 미사용 딥러닝·벡터DB 패키지(`torch`, `sentence-transformers`, `chromadb`)를 제거하고 경량 `scikit-learn` TF-IDF RAG 파이프라인으로 통합하여 Docker 이미지 용량 수 GB 절감 및 빌드 시간 40초대로 단축
- **MCP 2.x 메이저 업데이트 호환성 대응:** `mcp` 2.x 릴리스로 인한 `FastMCP` 모듈 경로 변경(`ModuleNotFoundError`)을 진단하고, `requirements.txt` 버전 핀(`mcp[cli]>=1.2.0,<2.0.0`)을 명시하여 프로덕션 호환성 확보
- **FastAPI 비동기 루프 및 MCP `stdio` 콜드 스타트 안정화:** FastAPI 비동기 이벤트 루프와 에이전트 호출 간 충돌을 전 구간 `async/await` 파이프라인으로 통일하고, 컨테이너 초기 기동 시 MCP `stdio` 연결 타임아웃 상향(5s→30s) 및 중첩 응답 파싱 가드레일을 적용해 `0 MW` 반환 오류 차단
- **구버전 LLM 지원 종료(404) 대응 및 폴백 풀 최적화:** 신규 API 키에서 지원 종료된 구버전 모델(`gemini-2.5-flash`)을 제거하고 검증된 Gemini 3.x 4종 모델 풀로 재구성하여 불필요한 API 재시도 지연 제거

---

## 📁 Project Structure

```text
├── backend/
│   ├── docs/               # 전력수급 경보 및 이상기후 대응 매뉴얼 (RAG 지식베이스)
│   ├── requirements.txt    # 경량화된 프로덕션 파이썬 패키지 목록
│   ├── Dockerfile          # 비루트(appuser) 기반 FastAPI 백엔드 컨테이너 설정
│   ├── .dockerignore       # 이미지 빌드 시 .env 및 불필요 파일 유입 차단
│   ├── main.py             # Pydantic 엄격 검증·전역 예외 마스킹·Fail-safe 적용 API 서버
│   ├── adk_agent.py        # Google ADK 기반 오케스트레이션, 가드레일 및 MCPToolset 연동
│   ├── mcp_server.py       # 독립 실행형 표준 MCP 서버 (수요 예측·OOD 판별 및 RAG 도구 제공)
│   ├── energy_agent.py     # (Legacy v1) 단일 프로세스 기반 Function Calling 에이전트
│   ├── rag_engine.py       # H2 섹션 청킹 및 문자 N-gram TF-IDF 기반 로컬 문서 검색 엔진
│   ├── restore_data.py     # 데이터 전처리, 지역 가중치 계산 및 모델 학습
│   ├── cv_test.py          # 5-Fold 교차 검증 스크립트
│   └── evaluate_model.py   # 최종 모델 성능 지표 평가 스크립트
├── frontend/
│   ├── public/             # 지역 전력 소비 가중 평균 기온 산정 근거 안내 페이지
│   ├── src/                # React + TypeScript 시뮬레이터 및 리스크 분석 대시보드
│   ├── Dockerfile          # React 빌드 및 Nginx 멀티스테이지 이미지 설정
│   └── nginx.conf          # HTTPS 리다이렉트, 6대 보안 헤더, Rate Limiting 및 /api 프록시 설정
├── .dockerignore           # 루트 컨텍스트 시크릿 제외 설정
└── docker-compose.yml      # 포트 격리 및 읽기 전용 인증서 볼륨 적용 컨테이너 오케스트레이션
```

---

## 🚀 Getting Started

### 1. Environment Variables
`backend/.env` 파일을 생성하고 Gemini API 키를 설정합니다.
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 2. Run with Docker Compose (Production)
```bash
docker compose up -d --build
```

### 3. Run Backend Server (Local)
```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### 4. Run Frontend Dashboard (Local)
```bash
cd frontend
npm install
npm run dev
```