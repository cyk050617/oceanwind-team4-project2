"""
Open-Meteo 예보 API - 6개 관측소 위치에서 기상 예보 데이터 취득
과거 2일 + 오늘 포함 4일(오늘~3일 후), 1시간 간격, API 키 불필요
v2: 강제 재배포 트리거

반환: DataFrame
  columns: 관측시간(tz-naive KST), station, 기압(hPa), 풍속(m/s), 풍향_sin, 풍향_cos
"""
import math
import numpy as np
import pandas as pd
import requests

OM_URL = 'https://api.open-meteo.com/v1/forecast'

STATIONS = {
    '고흥발포': {'lat': 34.481111, 'lon': 127.342778},
    '목포':     {'lat': 34.779722, 'lon': 126.375556},
    '여수':     {'lat': 34.747222, 'lon': 127.765556},
    '완도':     {'lat': 34.315556, 'lon': 126.759722},
    '진도':     {'lat': 34.377778, 'lon': 126.308611},
    '흑산도':   {'lat': 34.684167, 'lon': 125.435556},
}


def _fetch_one(lat: float, lon: float, station_name: str) -> pd.DataFrame:
    params = {
        'latitude':        lat,
        'longitude':       lon,
        'hourly':          'surface_pressure,windspeed_10m,winddirection_10m',
        'past_days':       2,
        'forecast_days':   4,   # 오늘 포함 4일 = 앱에서 고를 수 있는 '오늘 ~ 3일 후' 전체
        'timezone':        'Asia/Seoul',
        'wind_speed_unit': 'ms',
    }
    r = requests.get(OM_URL, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    hourly   = data['hourly']
    times    = pd.to_datetime(hourly['time'])
    pressure = hourly['surface_pressure']
    windspd  = hourly['windspeed_10m']
    winddir  = hourly['winddirection_10m']

    rows = []
    for i in range(len(times)):
        t  = times[i]
        pa = pressure[i]
        ws = windspd[i]
        wd = winddir[i]
        # Open-Meteo가 tz-aware 반환 시 naive로 통일
        ts = t.tz_localize(None) if t.tzinfo is not None else t
        rows.append({
            '관측시간': ts,
            'station':  station_name,
            '기압(hPa)': float(pa) if pa is not None else np.nan,
            '풍속(m/s)': float(ws) if ws is not None else np.nan,
            '풍향_sin':  math.sin(math.radians(float(wd))) if wd is not None else np.nan,
            '풍향_cos':  math.cos(math.radians(float(wd))) if wd is not None else np.nan,
        })
    return pd.DataFrame(rows)


def fetch_all_stations() -> tuple[pd.DataFrame, str]:
    """6개 관측소 위치에서 Open-Meteo 예보 데이터 반환 (API 키 불필요).

    Returns:
        (DataFrame, data_date_str)
    """
    frames = []
    for name, info in STATIONS.items():
        try:
            df = _fetch_one(info['lat'], info['lon'], name)
            if not df.empty:
                frames.append(df)
        except Exception as e:
            print(f'[WARN] {name} Open-Meteo 취득 실패: {e}')

    if not frames:
        raise RuntimeError('모든 관측소에서 Open-Meteo 데이터 취득 실패 — 네트워크를 확인하세요.')

    result = (pd.concat(frames, ignore_index=True)
              .sort_values(['station', '관측시간'])
              .reset_index(drop=True))
    data_date = pd.Timestamp.now(tz='Asia/Seoul').strftime('%Y-%m-%d %H시') + ' (Open-Meteo)'
    return result, data_date
