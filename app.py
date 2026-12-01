"""
갯벌 안전 예측 서비스 — 전남 연안 조위 예보 기반

Flow:
  1. 접속 즉시: 오늘(KST) + 내 위치에서 가장 가까운 갯벌 결과 표시
     (위치 권한 거부·50km 밖이면 대표 갯벌)
  2. 지도에서 갯벌 마커를 누르거나, 아무 지점이나 눌러 위치 변경
  3. 하루 타임라인 → 진입 시각 슬라이더 → 판정 카드
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium
from streamlit_js_eval import get_geolocation
from datetime import datetime, timedelta, timezone, time as dtime

sys.path.insert(0, os.path.dirname(__file__))
import fetch_weather
import predict as pred_module

st.set_page_config(
    page_title='갯벌 안전 예측',
    page_icon='🌊',
    layout='wide',
)

# ── 상수 ─────────────────────────────────────────────────────────────────────
KST = timezone(timedelta(hours=9))   # 한국은 서머타임 없음 → 고정 +9h

# 이름: (위도, 경도, 조위관측소 有無, 지도 라벨)
# 🌿 = 관측소 없는 갯벌 (임의 좌표 예측)  📡 = 조위관측소 위치 (관측 데이터 보유)
SITES = {
    # ── 관측소 없는 갯벌 ──────────────────────────────────────
    '순천만 갯벌':           (34.90, 127.47, False, '순천만'),
    '벌교 갯벌 (꼬막 체험)': (34.84, 127.35, False, '벌교'),
    '여자만 갯벌':           (34.70, 127.60, False, '여자만'),
    '강진만 갯벌':           (34.60, 126.78, False, '강진만'),
    '해남 화원 갯벌':        (34.57, 126.60, False, '해남 화원'),
    '신안 증도 갯벌':        (35.00, 126.14, False, '신안 증도'),
    '무안 황토 갯벌':        (34.99, 126.44, False, '무안'),
    '함평 돌머리해수욕장':   (35.05, 126.42, False, '함평'),
    # ── 조위관측소 위치 ──────────────────────────────────────
    '목포 (조위관측소)':     (34.779722, 126.375556, True, '목포'),
    '여수 (조위관측소)':     (34.747222, 127.765556, True, '여수'),
    '완도 (조위관측소)':     (34.315556, 126.759722, True, '완도'),
    '진도 (조위관측소)':     (34.377778, 126.308611, True, '진도'),
    '고흥발포 (조위관측소)': (34.481111, 127.342778, True, '고흥발포'),
    '흑산도 (조위관측소)':   (34.684167, 125.435556, True, '흑산도'),
}


def site_icon(name: str) -> str:
    return '📡' if SITES[name][2] else '🌿'
DEFAULT_SITE = '신안 증도 갯벌'
NEAR_KM = 50                       # 이 거리 안에 갯벌이 있어야 '내 근처'로 자동 선택
CUSTOM_LABEL = '📌 지도에서 고른 지점'
LAT_RANGE, LON_RANGE = (33.0, 36.5), (124.0, 130.0)   # 모델이 다룰 수 있는 범위

COLOR_HEX = {'green': '#28a745', 'orange': '#fd7e14', 'red': '#dc3545'}
VERDICT_LABEL = {'green': '✅ 안전', 'orange': '⚠️ 주의', 'red': '🚫 위험'}
STATUS_WORD = {'green': '안전', 'orange': '주의', 'red': '위험'}


def now_kst() -> datetime:
    """서버 시간대(Streamlit Cloud = UTC)와 무관하게 한국 시각 반환 (tz-naive)."""
    return datetime.now(KST).replace(tzinfo=None)


def _fmt_duration(minutes: int) -> str:
    if minutes < 60:
        return f'{minutes}분'
    h, m = divmod(minutes, 60)
    return f'{h}시간 {m}분' if m else f'{h}시간'


def _dist(lat1, lon1, lat2, lon2) -> float:
    return pred_module._haversine_km(lat1, lon1, lat2, lon2)


def nearest_site(lat, lon) -> tuple[str, float]:
    name = min(SITES, key=lambda s: _dist(lat, lon, SITES[s][0], SITES[s][1]))
    return name, _dist(lat, lon, SITES[name][0], SITES[name][1])


# ── 계산 (캐시) ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def load_weather():
    return fetch_weather.fetch_all_stations()


@st.cache_data(ttl=600, show_spinner=False)
def site_status_at(hour_key: str) -> dict:
    """모든 갯벌의 해당 시각 안전 등급 (지도 마커 색상용, 천문조 기준)."""
    t0 = pd.Timestamp(hour_key)
    times = pd.date_range(t0, periods=19, freq='10min')
    out = {}
    for name, (la, lo, *_) in SITES.items():
        a = pred_module.compute_astro_tide(la, lo, times)
        out[name] = pred_module.safety_level(float(np.max(a) - a[0]))[1]
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def compute_day(lat, lon, day):
    daily_df = pred_module.compute_daily_safety(lat, lon, day)
    times = pd.date_range(datetime.combine(day, dtime()), periods=24, freq='h')
    astro = pred_module.compute_astro_tide(lat, lon, times)
    return daily_df, astro


def surge_at(weather_df, t: datetime, lat, lon) -> float | None:
    """폭풍해일(cm). 기상 예보 범위 밖(직전 24h 기상 필요)이면 None."""
    if weather_df is None:
        return None
    t_min, t_max = weather_df['관측시간'].min(), weather_df['관측시간'].max()
    ts = pd.Timestamp(t).floor('h')
    if ts - timedelta(hours=24) < t_min or ts > t_max:
        return None
    return pred_module.predict_surge(weather_df, t, lat, lon)


# ── 세션 상태 초기화 ─────────────────────────────────────────────────────────
ss = st.session_state
if 'sel' not in ss:
    la, lo = SITES[DEFAULT_SITE][:2]
    ss.sel = {'name': DEFAULT_SITE, 'lat': la, 'lon': lo}
    ss.loc_msg = ('info', '대표 갯벌을 보여드리고 있어요. 위치 권한을 허용하면 가까운 갯벌로 바뀌어요.')
    ss.manual = False          # 사용자가 직접 고른 뒤에는 자동 위치로 덮어쓰지 않음
    ss.geo_req = 0             # 0 = 접속 시 자동 요청, 이후 '내 위치' 버튼마다 +1
    ss.geo_done = -1
    ss.user_loc = None
    ss.prev_obj_click = None
    ss.prev_map_click = None


def select_site(name: str, manual: bool = True):
    la, lo = SITES[name][:2]
    ss.sel = {'name': name, 'lat': la, 'lon': lo}
    ss.manual = ss.manual or manual


# ── 내 위치 (브라우저 위치 권한) ─────────────────────────────────────────────
geo = get_geolocation(component_key=f'geo_{ss.geo_req}')
if geo is not None and ss.geo_done != ss.geo_req:
    ss.geo_done = ss.geo_req
    explicit = ss.geo_req > 0          # 버튼으로 요청한 경우엔 수동 선택도 덮어씀
    if 'coords' in geo:
        ulat, ulon = geo['coords']['latitude'], geo['coords']['longitude']
        ss.user_loc = (ulat, ulon)
        name, d = nearest_site(ulat, ulon)
        if d <= NEAR_KM:
            if explicit or not ss.manual:
                select_site(name, manual=False)
            ss.loc_msg = ('success', f'📍 내 위치에서 가장 가까운 갯벌이에요 ({d:.0f}km)')
        else:
            ss.loc_msg = ('info', f'내 위치 근처({NEAR_KM}km 이내)에 지원하는 갯벌이 없어 대표 갯벌을 보여드려요. '
                                  f'(가장 가까운 {name}까지 {d:.0f}km)')
    else:
        ss.loc_msg = ('info', '위치 정보를 받지 못해 대표 갯벌을 보여드려요. 지도에서 직접 골라 보세요.')

# ── 헤더 ─────────────────────────────────────────────────────────────────────
st.title('🌊 갯벌, 지금 들어가도 될까?')
st.caption('전남 연안 갯벌의 물때를 예측해 안전한 시간을 알려드려요. 지도에서 갯벌을 누르거나 아무 바닷가나 눌러 보세요.')

today = now_kst().date()
now_hour_key = now_kst().replace(minute=0, second=0, microsecond=0).isoformat()
status_now = site_status_at(now_hour_key)

map_col, ctrl_col = st.columns([3, 2], gap='large')

# ── 오른쪽: 위치·날짜 컨트롤 ─────────────────────────────────────────────────
with ctrl_col:
    is_custom = ss.sel['name'] == CUSTOM_LABEL
    options = list(SITES) + ([CUSTOM_LABEL] if is_custom else [])
    ss.site_box = ss.sel['name']

    def _on_box():
        if ss.site_box in SITES:
            select_site(ss.site_box)

    st.selectbox('📍 갯벌 위치', options, key='site_box', on_change=_on_box,
                 format_func=lambda n: n if n == CUSTOM_LABEL else
                 f'{site_icon(n)} {n} — 지금 {STATUS_WORD[status_now[n]]}',
                 help='🌿 관측소 없는 갯벌 — AI가 임의 좌표를 예측 | 📡 조위관측소 — 학습 데이터 보유 위치')

    kind, msg = ss.loc_msg
    (st.success if kind == 'success' else st.info)(msg)

    if st.button('📍 내 위치로 다시 찾기', use_container_width=True):
        ss.geo_req += 1
        st.rerun()

    selected_date = st.date_input('📅 날짜', value=today, key='date')

    lat, lon = ss.sel['lat'], ss.sel['lon']
    if is_custom:
        st.caption(f'선택 좌표: {lat:.4f}°N, {lon:.4f}°E')
    elif not SITES[ss.sel['name']][2]:
        st.caption('🌿 조위관측소가 없는 갯벌이에요. 주변 관측소 데이터로 AI가 추정합니다.')
    else:
        st.caption('📡 조위관측소 위치예요. 실제 관측 데이터로 학습한 지점입니다.')

# ── 왼쪽: 지도 ───────────────────────────────────────────────────────────────
with map_col:
    m = folium.Map(location=[34.65, 126.75], zoom_start=8, control_scale=True)
    lats = [v[0] for v in SITES.values()]
    lons = [v[1] for v in SITES.values()]
    m.fit_bounds([[min(lats) - 0.05, min(lons) - 0.05], [max(lats) + 0.05, max(lons) + 0.05]])

    for name, (la, lo, has_station, short) in SITES.items():
        is_sel = name == ss.sel['name']
        color = COLOR_HEX[status_now[name]]
        folium.CircleMarker(
            location=[la, lo],
            radius=12 if is_sel else 8,
            color='#111' if is_sel else 'white',
            weight=4 if is_sel else 2,
            fill=True, fill_color=color, fill_opacity=0.9,
            tooltip=folium.Tooltip(
                f'<span style="font-size:11px;{"font-weight:700;" if is_sel else ""}">'
                f'{"📡" if has_station else "🌿"} {short}</span>',
                permanent=True, direction='right', offset=(10, 0)),
        ).add_to(m)

    if is_custom:
        folium.Marker([lat, lon], tooltip='📌 고른 지점',
                      icon=folium.Icon(color='purple', icon='map-pin', prefix='fa')).add_to(m)
    if ss.user_loc:
        folium.CircleMarker(ss.user_loc, radius=7, color='white', weight=3,
                            fill=True, fill_color='#1a73e8', fill_opacity=1,
                            tooltip='내 위치').add_to(m)

    map_state = st_folium(
        m, height=430, use_container_width=True, key='map',
        returned_objects=['last_object_clicked', 'last_clicked'],
    )
    st.caption('원 색깔: 🟢 안전 · 🟡 주의 · 🔴 위험 (지금 시각 기준) | 🌿 관측소 없는 갯벌 · 📡 조위관측소 | 테두리 굵은 원 = 선택됨')

# 지도 클릭 처리: 마커 클릭 → 그 갯벌, 빈 곳 클릭 → 그 좌표
if map_state:
    obj = map_state.get('last_object_clicked')
    clk = map_state.get('last_clicked')
    changed = False
    if obj and obj != ss.prev_obj_click:
        ss.prev_obj_click = obj
        name, d = nearest_site(obj['lat'], obj['lng'])
        if d < 1 and name != ss.sel['name']:
            select_site(name)
            changed = True
    elif clk and clk != ss.prev_map_click:
        ss.prev_map_click = clk
        cl, cn = clk['lat'], clk['lng']
        name, d = nearest_site(cl, cn)
        if d < 1:
            if name != ss.sel['name']:
                select_site(name)
                changed = True
        elif LAT_RANGE[0] <= cl <= LAT_RANGE[1] and LON_RANGE[0] <= cn <= LON_RANGE[1]:
            ss.sel = {'name': CUSTOM_LABEL, 'lat': round(cl, 4), 'lon': round(cn, 4)}
            ss.manual = True
            changed = True
        else:
            st.toast('이 서비스는 전남 연안 근처만 예측할 수 있어요.', icon='⚠️')
    if changed:
        st.rerun()

st.divider()

# ── 계산 ─────────────────────────────────────────────────────────────────────
lat, lon = ss.sel['lat'], ss.sel['lon']
with st.spinner('물때 계산 중...'):
    daily_df, astro_24h = compute_day(lat, lon, selected_date)
    try:
        weather_df, data_date = load_weather()
    except Exception:
        weather_df, data_date = None, None

    base_dt = datetime.combine(selected_date, dtime())
    times_24h_ts = pd.date_range(base_dt, periods=24, freq='h')
    surge_raw = [surge_at(weather_df, t.to_pydatetime(), lat, lon) for t in times_24h_ts]
    surge_24h = np.array([s if s is not None else 0.0 for s in surge_raw])
    tide_24h = astro_24h + surge_24h
    n_no_surge = sum(s is None for s in surge_raw)

# ── 하루 타임라인 ────────────────────────────────────────────────────────────
place = ss.sel['name'] if ss.sel['name'] != CUSTOM_LABEL else '고른 지점'
date_str = selected_date.strftime('%m월 %d일')
st.subheader(f'📅 {place} · {date_str} 하루 물때')

if weather_df is None:
    st.warning('기상 예보를 불러오지 못해 **날씨 영향(폭풍해일) 없이 천문조만으로** 계산했어요. 잠시 후 새로고침해 보세요.')
elif n_no_surge == 24:
    st.info('이 날짜는 기상 예보 범위(오늘 기준 −1일 ~ +2일) 밖이라 **날씨 영향 없이 천문조만으로** 계산했어요.')
elif n_no_surge > 0:
    st.info(f'일부 시간({n_no_surge}시간)은 기상 예보 범위 밖이라 천문조만으로 계산했어요.')

fig = go.Figure()
color_rgba = {
    'green':  'rgba(40,167,69,0.18)',
    'orange': 'rgba(253,126,20,0.18)',
    'red':    'rgba(220,53,69,0.18)',
}
for _, row in daily_df.iterrows():
    hour = int(row['진입 시각'][:2])
    fig.add_vrect(
        x0=times_24h_ts[hour], x1=times_24h_ts[hour] + timedelta(hours=1),
        fillcolor=color_rgba[row['_color']], layer='below', line_width=0,
    )
fig.add_trace(go.Scatter(
    x=times_24h_ts, y=tide_24h, name='예측 조위',
    line=dict(color='dodgerblue', width=2.5),
    fill='tozeroy', fillcolor='rgba(30,144,255,0.08)',
    hovertemplate='%{x|%H:%M}  %{y:.0f} cm<extra></extra>',
))
if selected_date == today:
    fig.add_vline(x=pd.Timestamp(now_kst()), line_dash='dash', line_color='gray',
                  annotation_text='지금', annotation_position='top right')
fig.update_layout(
    xaxis=dict(title='시각', tickformat='%H시', dtick=3600000 * 2),
    yaxis_title='조위 (cm)', height=300,
    margin=dict(l=50, r=20, t=20, b=40), showlegend=False,
)
st.markdown(
    '<div style="display:flex;flex-wrap:wrap;gap:16px;font-size:13px;margin-bottom:6px;">'
    '<span>🟢 안전 (3시간 안에 물 50cm 미만 상승)</span>'
    '<span>🟡 주의 (50~100cm)</span>'
    '<span>🔴 위험 (100cm 이상)</span></div>',
    unsafe_allow_html=True,
)
st.plotly_chart(fig, use_container_width=True)

# ── 진입 시각 선택 ───────────────────────────────────────────────────────────
st.subheader('⏰ 언제 들어갈 계획인가요?')
default_hour = now_kst().hour if selected_date == today else 9
sel_hour = st.slider('들어갈 시각', min_value=0, max_value=23, value=default_hour, format='%d시')

sel_row = daily_df.iloc[sel_hour]
color = sel_row['_color']
rise_3h = sel_row['_rise']
entry_time = base_dt.replace(hour=sel_hour)

times_3h = pd.date_range(entry_time, periods=19, freq='10min')
astro_3h = pred_module.compute_astro_tide(lat, lon, times_3h)
safe_min, deadline = pred_module.compute_safe_window(astro_3h, entry_time)
tide_entry = float(tide_24h[sel_hour])
tide_after = float(astro_3h[-1]) + float(surge_24h[sel_hour])

st.markdown(f"""
<div style="background:{color_rgba[color]};border-left:6px solid {COLOR_HEX[color]};
            border-radius:12px;padding:20px 24px;margin:8px 0 16px;">
  <div style="font-size:28px;font-weight:700;margin-bottom:8px;">
    {sel_hour:02d}:00 진입 — {VERDICT_LABEL[color]}
  </div>
  <div style="font-size:15px;opacity:0.8;">
    들어간 뒤 3시간 동안 물이 최대 <b>{rise_3h:+.0f} cm</b> 차올라요
  </div>
</div>
""", unsafe_allow_html=True)

col_a, col_b, col_c = st.columns(3)
if color == 'green':
    col_a.metric('✅ 활동 가능 시간', _fmt_duration(safe_min) + ' 이상')
    col_b.metric('들어갈 때 조위', f'{tide_entry:.0f} cm')
    col_c.metric('3시간 후 조위', f'{tide_after:.0f} cm')
    st.success(f'🕒 **{sel_hour:02d}:00에 들어가면 {_fmt_duration(safe_min)} 이상 안전하게 활동할 수 있어요.**')
elif color == 'orange':
    deadline_str = deadline.strftime('%H:%M')
    col_a.metric('⚠️ 권장 활동 시간', _fmt_duration(safe_min))
    col_b.metric('나와야 하는 시각', deadline_str)
    col_c.metric('들어갈 때 조위', f'{tide_entry:.0f} cm')
    st.warning(f'⚠️ **{deadline_str}까지는 나오세요.** 짧은 활동만 가능해요.')
else:
    col_a.metric('🚫 활동 불가', '진입 위험')
    col_b.metric('3시간 물 상승', f'{rise_3h:+.0f} cm')
    col_c.metric('들어갈 때 조위', f'{tide_entry:.0f} cm')
    st.error('🚫 **이 시간대에는 갯벌에 들어가지 마세요.** 물이 빠르게 차올라요.')

surge_at_sel = float(surge_24h[sel_hour])
if abs(surge_at_sel) > 20:
    st.warning(
        f'⚠️ **날씨 영향 주의**: {sel_hour:02d}시 날씨 때문에 바닷물 높이가 약 {abs(surge_at_sel):.0f}cm '
        f'{"더 높아질" if surge_at_sel > 0 else "낮아질"} 것으로 예측돼요 (AI 추정, 참고용)'
    )

# ── 6시간 상세 그래프 ────────────────────────────────────────────────────────
with st.expander('📈 들어간 뒤 6시간 물높이 자세히 보기', expanded=False):
    times_6h = pd.date_range(entry_time, periods=37, freq='10min')
    astro_6h = pred_module.compute_astro_tide(lat, lon, times_6h)
    hours_6h = pd.date_range(entry_time, periods=7, freq='h')
    surge_hrs = np.array([(surge_at(weather_df, t.to_pydatetime(), lat, lon) or 0.0) for t in hours_6h])
    surge_6h = np.interp(np.arange(37), np.arange(7) * 6, surge_hrs)
    tide_6h = astro_6h + surge_6h

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=times_6h, y=astro_6h, name='천문조 (달·해 영향)',
                              line=dict(color='royalblue', dash='dot', width=1.5)))
    fig2.add_trace(go.Scatter(x=times_6h, y=tide_6h, name='예측 조위 (날씨 포함)',
                              line=dict(color='dodgerblue', width=2.5),
                              fill='tonexty', fillcolor='rgba(30,144,255,0.1)'))
    fig2.add_vline(x=pd.Timestamp(entry_time), line_dash='dash', line_color='gray',
                   annotation_text=f'진입 {sel_hour:02d}:00', annotation_position='top right')
    if deadline < times_6h[-1]:
        fig2.add_vline(x=pd.Timestamp(deadline), line_dash='dot', line_color='orange',
                       annotation_text=f'나올 시각 {deadline.strftime("%H:%M")}',
                       annotation_position='top left')
    fig2.update_layout(xaxis=dict(title='시각', tickformat='%H:%M'), yaxis_title='조위 (cm)',
                       height=280, margin=dict(l=40, r=20, t=20, b=40),
                       legend=dict(orientation='h', y=1.12))
    st.plotly_chart(fig2, use_container_width=True)

# ── 서비스 설명 / 메타 정보 ──────────────────────────────────────────────────
with st.expander('ℹ️ 이 예측은 어떻게 만들었나요?'):
    st.markdown("""
    | 구성 | 내용 |
    |------|------|
    | 🌙 천문조 | 달·해의 인력으로 생기는 규칙적인 물때. 가까운 조위관측소의 조화상수(utide)로 계산 |
    | 🌬️ 폭풍해일 | 기압·바람 때문에 생기는 추가 물높이. 6개 관측소 위치의 Open-Meteo 기상 예보 + LightGBM AI |
    | 📍 임의 지점 | 관측소가 없는 갯벌도 좌표만 있으면 두 값을 더해 예측 |
    | ✅ 판정 기준 | 들어간 뒤 3시간 동안 물이 50cm 미만 상승 → 안전, 50~100cm → 주의, 100cm 이상 → 위험 |
    """)

near = pred_module.nearest_station(lat, lon)
dist_km = _dist(lat, lon, pred_module.STATIONS[near]['lat'], pred_module.STATIONS[near]['lon'])
if dist_km > 60:
    st.warning(f'선택한 지점이 가장 가까운 조위관측소({near})에서 {dist_km:.0f}km 떨어져 있어 정확도가 낮을 수 있어요.')
st.caption(
    f'🗺️ 천문조 기준 관측소: **{near}** ({dist_km:.1f} km) | '
    f'AI 모델: LightGBM (LOSO 조위 R²=0.936) | '
    f'기상 예보: {data_date or "불러오기 실패"}'
)
st.caption('⚠️ 수업 프로젝트 결과물로 참고용입니다. 실제 갯벌에 들어갈 때는 국립해양조사원 물때표와 해경 안내를 꼭 확인하세요.')

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption('국립목포대학교 AI소프트웨어프로젝트Lab | 4팀 (장성호·최연경·유동석) | 지도교수: 조용호')
