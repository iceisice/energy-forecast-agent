import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# 시·도별 전력 소비 비중 (%)
REGION_WEIGHTS = {
    '경기': 23.4, '충남': 10.2, '서울': 8.9, '경북': 8.2, '경남': 6.5,
    '전남': 6.4, '울산': 5.9, '충북': 5.5, '인천': 4.9, '전북': 4.0,
    '부산': 3.8, '강원': 3.1, '대구': 2.7, '광주': 1.6, '대전': 1.6,
    '세종': 0.8, '제주': 1.1
}

# 기상청 ASOS 관측소 번호를 시·도별로 정리
REGION_STATIONS = {
    '서울': [108],
    '인천': [102, 112, 201],
    '경기': [98, 99, 119, 202, 203],
    '강원': [90, 93, 95, 100, 101, 104, 105, 106, 114, 121, 211, 212, 216, 217],
    '충북': [127, 131, 135, 181, 221, 226],
    '충남': [129, 177, 232, 235, 236, 238],
    '대전': [133],
    '세종': [239],
    '전북': [140, 146, 172, 243, 244, 245, 247, 248, 251, 254],
    '전남': [165, 168, 169, 170, 174, 252, 258, 259, 260, 261, 262, 266, 268],
    '광주': [156],
    '경북': [115, 130, 136, 137, 138, 271, 272, 273, 276, 277, 278, 279, 281, 283],
    '대구': [143],
    '경남': [155, 162, 192, 253, 255, 257, 263, 264, 284, 285, 288, 289, 294, 295],
    '부산': [159, 296],
    '울산': [152],
    '제주': [184, 185, 188, 189],
}
STATION_REGION = {stn: region for region, stns in REGION_STATIONS.items() for stn in stns}

# 2025년 한국 공휴일
HOLIDAYS_2025 = [
    '2025-01-01', # 신정
    '2025-01-28', '2025-01-29', '2025-01-30', # 설날 연휴
    '2025-03-01', '2025-03-03', # 삼일절 및 대체공휴일
    '2025-05-05', # 어린이날
    '2025-05-06', # 부처님오신날
    '2025-06-06', # 현충일
    '2025-08-15', # 광복절
    '2025-10-03', # 개천절
    '2025-10-05', '2025-10-06', '2025-10-07', # 추석 연휴
    '2025-10-08', # 대체공휴일
    '2025-10-09', # 한글날
    '2025-12-25'  # 성탄절
]


def weighted_weather(w_data):
    """시·도별로 먼저 평균한 뒤 전력 소비 비중을 곱해 시간별 전국 값을 만든다."""
    unknown = set(w_data['stn_id']) - set(STATION_REGION)
    if unknown:
        raise ValueError(f"시·도가 정해지지 않은 관측소: {sorted(unknown)}")

    w_data['region'] = w_data['stn_id'].map(STATION_REGION)
    region_mean = w_data.groupby(['timestamp', 'region'])[['temperature', 'humidity']].mean()
    weights = pd.Series(REGION_WEIGHTS)

    result = {}
    for col in ['temperature', 'humidity']:
        table = region_mean[col].unstack('region')
        # 값이 빈 시·도는 그 시각의 비중 합계에서도 뺀다
        result[col] = (table * weights).sum(axis=1) / (table.notna() * weights).sum(axis=1)
    return pd.DataFrame(result).reset_index()


def restore_sensitive():
    p_df = pd.read_csv('한국전력거래소_시간별 전국 전력수요량_20251231.csv', encoding='cp949')
    w_df = pd.read_csv('OBS_ASOS_TIM_20260426195628.csv', encoding='cp949', low_memory=False)

    p_df.columns = ['date'] + [f'{i}' for i in range(1, 25)]
    p_long = p_df.melt(id_vars=['date'], var_name='hour', value_name='usage')
    p_long['date'] = pd.to_datetime(p_long['date']).dt.strftime('%Y-%m-%d')
    p_long['hour'] = p_long['hour'].astype(int) - 1
    p_long['usage'] = p_long['usage'].interpolate().ffill().bfill()

    w_data = w_df.iloc[:, [0, 2, 3, 11]].copy()
    w_data.columns = ['stn_id', 'timestamp', 'temperature', 'humidity']
    w_data['timestamp'] = pd.to_datetime(w_data['timestamp'], errors='coerce')
    w_data = w_data.dropna(subset=['timestamp'])

    w_grouped = weighted_weather(w_data)
    w_grouped['date'] = w_grouped['timestamp'].dt.strftime('%Y-%m-%d')
    w_grouped['hour'] = w_grouped['timestamp'].dt.hour
    w_grouped['month'] = w_grouped['timestamp'].dt.month

    merged = pd.merge(p_long, w_grouped[['date', 'hour', 'temperature', 'humidity', 'month']], on=['date', 'hour'], how='left')
    merged = merged.sort_values(['date', 'hour']).reset_index(drop=True)
    merged['temperature'] = merged['temperature'].interpolate().ffill().bfill()
    merged['humidity'] = merged['humidity'].interpolate().ffill().bfill()

    # 주말 및 공휴일 피처 추가
    merged['is_weekend'] = pd.to_datetime(merged['date']).dt.weekday.apply(lambda x: 1 if x >= 5 else 0)
    merged['is_holiday'] = merged['date'].apply(lambda x: 1 if x in HOLIDAYS_2025 else 0)
    merged['timestamp'] = merged.apply(lambda row: f"{row['date']} {int(row['hour']):02d}:00:00", axis=1)

    features = ['temperature', 'humidity', 'hour', 'month', 'is_weekend', 'is_holiday']
    X = merged[features]
    y = merged['usage']

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

    joblib.dump(model, "energy_model.pkl")
    merged.to_csv("energy_data.csv", index=False)

    low, high = X[['temperature', 'humidity']].quantile(0.01), X[['temperature', 'humidity']].quantile(0.99)
    print(f"학습 범위(1%~99%): 기온 {low['temperature']:.1f}~{high['temperature']:.1f}, 습도 {low['humidity']:.1f}~{high['humidity']:.1f}")
    print("모델과 데이터를 저장했습니다.")


if __name__ == "__main__":
    restore_sensitive()
