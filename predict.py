"""
조위 예측 파이프라인

입력:
  - lat, lon: 목표 지점 좌표
  - weather_df: fetch_weather.fetch_all_stations() 반환값
  - target_time: 예측할 시각 (기본 현재)
  - horizon_h: 예측 시간 범위 (기본 6)

반환:
  - times: 예측 시각 배열 (target_time ~ target_time + horizon_h)
  - astro: 천문조(cm) 배열
  - surge_now: 현재 폭풍해일 추정값(cm)
  - tide: 조위 예측값 배열 (천문조 + surge_now 고정)
"""
import os
import math
import functools
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
import utide
from datetime import datetime, timedelta

BASE       = os.path.dirname(os.path.abspath(__file__))
COEF_DIR   = os.path.join(BASE, 'data', 'utide_coefs')
MODEL_PATH = os.path.join(BASE, 'data', 'model', 'model_booster.txt')

STATIONS = {
    '고흥발포': {'lat': 34.481111, 'lon': 127.342778},
    '목포':     {'lat': 34.779722, 'lon': 126.375556},
    '여수':     {'lat': 34.747222, 'lon': 127.765556},
    '완도':     {'lat': 34.315556, 'lon': 126.759722},
    '진도':     {'lat': 34.377778, 'lon': 126.308611},
    '흑산도':   {'lat': 34.684167, 'lon': 125.435556},
}

WEATHER_VARS = ['기압(hPa)', '풍속(m/s)', '풍향_sin', '풍향_cos']


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def nearest_station(lat: float, lon: float) -> str:
    return min(STATIONS, key=lambda s: _haversine_km(lat, lon, STATIONS[s]['lat'], STATIONS[s]['lon']))


@functools.lru_cache(maxsize=None)
def _load_utide_coef(station: str):
    path = os.path.join(COEF_DIR, f'{station}.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


def compute_astro_tide(lat: float, lon: float, times: pd.DatetimeIndex) -> np.ndarray:
    """목표 좌표에서 주어진 시각들의 천문조(cm) 계산. 가장 가까운 관측소 계수 사용."""
    near = nearest_station(lat, lon)
    info = _load_utide_coef(near)
    pred = utide.reconstruct(times, info['coef'], verbose=False)
    return pred.h


def _build_feature_row(weather_df: pd.DataFrame, target_time: datetime, lat: float, lon: float) -> np.ndarray:
    """LightGBM 입력 피처 1행 (130개) 구성."""
    # 현재 시각 기준 최신 1시간 데이터
    hour = pd.Timestamp(target_time).floor('h')

    # 각 관측소의 현재 기상값
    cur = {}
    for st in STATIONS:
        sub = weather_df[(weather_df['station'] == st) & (weather_df['관측시간'] <= hour)]
        if sub.empty:
            cur[st] = {v: np.nan for v in WEATHER_VARS}
        else:
            row = sub.iloc[-1]
            cur[st] = {v: row.get(v, np.nan) for v in WEATHER_VARS}

    # 가장 가까운 관측소 = self
    near = nearest_station(lat, lon)

    # base features (6)
    base = [
        cur[near].get('기압(hPa)', np.nan),
        cur[near].get('풍속(m/s)', np.nan),
        cur[near].get('풍향_sin',  np.nan),
        cur[near].get('풍향_cos',  np.nan),
        lat, lon,
    ]

    # time features (4)
    t = pd.Timestamp(target_time)
    time_f = [
        math.sin(2 * math.pi * t.month / 12),
        math.cos(2 * math.pi * t.month / 12),
        math.sin(2 * math.pi * t.hour / 24),
        math.cos(2 * math.pi * t.hour / 24),
    ]

    # lag features (96): 각 변수 × lag1~24, 가장 가까운 관측소 기준
    near_df = weather_df[weather_df['station'] == near].sort_values('관측시간').set_index('관측시간')
    lag_feats = []
    for var in WEATHER_VARS:
        series = near_df[var] if var in near_df.columns else pd.Series(dtype=float)
        for lag in range(1, 25):
            lag_time = hour - timedelta(hours=lag)
            val = series.get(lag_time, np.nan) if not series.empty else np.nan
            lag_feats.append(val)

    # spatial features (24): 6관측소 × 4변수
    spatial = []
    for st in STATIONS:
        for var in WEATHER_VARS:
            spatial.append(cur[st].get(var, np.nan))

    return np.array(base + time_f + lag_feats + spatial, dtype=np.float32).reshape(1, -1)


_MODEL_CACHE: object = None


def _get_model():
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = lgb.Booster(model_file=MODEL_PATH)
    return _MODEL_CACHE


def predict_surge(weather_df: pd.DataFrame, target_time: datetime, lat: float, lon: float) -> float:
    """LightGBM으로 폭풍해일(cm) 예측. 모델은 프로세스 내 1회만 로드."""
    model = _get_model()
    X = _build_feature_row(weather_df, target_time, lat, lon)
    return float(model.predict(X)[0])


def safety_level(rise_cm: float) -> tuple[str, str]:
    """3시간 조위 상승량(cm) 기준 안전 등급."""
    if rise_cm < 50:
        return '🟢 안전', 'green'
    elif rise_cm < 100:
        return '🟡 주의', 'orange'
    else:
        return '🔴 위험', 'red'


def compute_safe_window(astro: np.ndarray, entry_time: datetime,
                        warn_cm: float = 50.0) -> tuple[int, datetime]:
    """진입 시각부터 조위가 warn_cm 상승하기까지의 분(분) 반환.

    Returns:
        (safe_minutes, deadline)
        safe_minutes = warn_cm 초과까지 걸리는 분 (10분 단위)
        deadline     = 복귀 권장 시각
    """
    base = astro[0]
    for i, a in enumerate(astro):
        if a - base >= warn_cm:
            safe_min = i * 10
            deadline = entry_time + timedelta(minutes=safe_min)
            return safe_min, deadline
    total_min = (len(astro) - 1) * 10
    return total_min, entry_time + timedelta(minutes=total_min)


def compute_daily_safety(lat: float, lon: float, date) -> pd.DataFrame:
    """주어진 날짜의 1시간 단위 안전 등급 테이블 (00:00~23:00).

    각 시간에 진입했을 때 향후 3시간 최대 조위 상승량 기준으로 색상 분류.
    """
    rows = []
    base_dt = datetime.combine(date, datetime.min.time())
    for hour in range(24):
        t_start = pd.Timestamp(base_dt.replace(hour=hour))
        times_h = pd.date_range(t_start, periods=19, freq='10min')  # 3h = 18×10min
        astro_h = compute_astro_tide(lat, lon, times_h)
        # 진입 후 3h 동안 최대 상승량
        rise = float(np.max(astro_h) - astro_h[0])
        verdict, color = safety_level(rise)
        rows.append({
            '진입 시각': f'{hour:02d}:00',
            '3h 최대 상승': f'{rise:+.0f} cm',
            '안전 등급': verdict,
            '_color': color,
            '_rise': rise,
        })
    return pd.DataFrame(rows)


def run_pipeline(lat: float, lon: float, weather_df: pd.DataFrame,
                 target_time: datetime | None = None, horizon_h: int = 6):
    """
    Returns:
      times       : pd.DatetimeIndex (target_time ~ target_time + horizon_h, 10분 간격)
      astro       : np.ndarray  천문조(cm)
      surge_now   : float       현재 폭풍해일 예측(cm)
      tide        : np.ndarray  조위 예측 = 천문조 + surge_now
      rise_3h     : float       향후 3시간 최대 조위 변화(cm)
      verdict     : str, color  안전 판정
      safe_min    : int         안전 활동 가능 시간(분)
      deadline    : datetime    복귀 권장 시각
    """
    if target_time is None:
        target_time = datetime.now()

    times = pd.date_range(target_time, periods=horizon_h * 6 + 1, freq='10min')
    astro = compute_astro_tide(lat, lon, times)
    surge_now = predict_surge(weather_df, target_time, lat, lon)
    tide = astro + surge_now

    # 3시간 최대 상승량 (천문조 기준)
    astro_3h = astro[:19]   # 0 ~ 3h (19개 × 10min = 180min)
    rise_3h = float(np.max(astro_3h) - astro_3h[0])

    verdict, color = safety_level(rise_3h)
    safe_min, deadline = compute_safe_window(astro_3h, target_time)
    return times, astro, surge_now, tide, rise_3h, verdict, color, safe_min, deadline
