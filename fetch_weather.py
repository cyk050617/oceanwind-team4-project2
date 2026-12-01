"""
기상청 ASOS API - 6개 관측소 최근 25시간 기상 데이터 취득

반환: DataFrame
  columns: 관측시간, station, 기압(hPa), 풍속(m/s), 풍향_sin, 풍향_cos
"""
import os
import math
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

ASOS_URL = 'https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList'

STATIONS = {
    '고흥발포': {'asos_id': '262', 'lat': 34.481111, 'lon': 127.342778},
    '목포':     {'asos_id': '165', 'lat': 34.779722, 'lon': 126.375556},
    '여수':     {'asos_id': '168', 'lat': 34.747222, 'lon': 127.765556},
    '완도':     {'asos_id': '170', 'lat': 34.315556, 'lon': 126.759722},
    '진도':     {'asos_id': '268', 'lat': 34.377778, 'lon': 126.308611},
    '흑산도':   {'asos_id': '169', 'lat': 34.684167, 'lon': 125.435556},
}


def _fetch_one(asos_id: str, start_dt: datetime, end_dt: datetime, api_key: str) -> list[dict]:
    params = {
        'serviceKey': api_key,
        'pageNo': 1,
        'numOfRows': 72,
        'dataType': 'JSON',
        'dataCd': 'ASOS',
        'dateCd': 'HR',
        'startDt': start_dt.strftime('%Y%m%d'),
        'startHh': start_dt.strftime('%H'),
        'endDt':   end_dt.strftime('%Y%m%d'),
        'endHh':   end_dt.strftime('%H'),
        'stnIds':  asos_id,
    }
    r = requests.get(ASOS_URL, params=params, timeout=20)
    r.raise_for_status()
    resp = r.json().get('response', {})
    header = resp.get('header', {})
    if header.get('resultCode', '') not in ('00', ''):
        return []
    body = resp.get('body', {})
    if not body:
        return []
    items = body.get('items', {})
    return items.get('item', []) if isinstance(items, dict) else []


def _parse_rows(rows: list[dict], station_name: str) -> pd.DataFrame:
    records = []
    for row in rows:
        try:
            pa = float(row['pa']) if row.get('pa', '') != '' else np.nan
            ws = float(row['ws']) if row.get('ws', '') != '' else np.nan
            wd = float(row['wd']) if row.get('wd', '') != '' else np.nan
        except (ValueError, TypeError):
            pa, ws, wd = np.nan, np.nan, np.nan

        records.append({
            '관측시간':   pd.to_datetime(row['tm']),
            'station':  station_name,
            '기압(hPa)': pa,
            '풍속(m/s)': ws,
            '풍향_sin':  np.sin(math.radians(wd)) if not math.isnan(wd if wd == wd else float('nan')) else np.nan,
            '풍향_cos':  np.cos(math.radians(wd)) if not math.isnan(wd if wd == wd else float('nan')) else np.nan,
        })
    return pd.DataFrame(records)


def fetch_all_stations(api_key: str, hours: int = 25) -> tuple[pd.DataFrame, str]:
    """모든 6개 관측소의 최근 hours시간 기상 데이터 반환.

    기상청 ASOS 시간자료 API는 전날(어제) 자료까지만 제공한다.
    따라서 어제 날짜 기준으로 최근 hours시간 데이터를 취득한다.

    Returns:
        (DataFrame, data_date_str) - 데이터와 기준 날짜 문자열
    """
    now = datetime.utcnow() + timedelta(hours=9)  # KST
    # 현재 시각(KST) 기준으로 직전 정각까지 hours시간 취득
    end = now.replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=hours - 1)
    data_date = end.strftime('%Y-%m-%d %H시')

    frames = []
    for name, info in STATIONS.items():
        try:
            rows = _fetch_one(info['asos_id'], start, end, api_key)
            df = _parse_rows(rows, name)
            if not df.empty:
                frames.append(df)
            else:
                print(f'[WARN] {name} 데이터 없음')
        except Exception as e:
            print(f'[WARN] {name} 데이터 취득 실패: {e}')

    if not frames:
        raise RuntimeError('모든 관측소에서 데이터 취득 실패 — API 키 또는 네트워크를 확인하세요.')

    result = pd.concat(frames, ignore_index=True).sort_values(['station', '관측시간']).reset_index(drop=True)
    return result, data_date
