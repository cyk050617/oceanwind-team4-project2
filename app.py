"""
갯벌 안전 예측 서비스 — 전남 연안 조위 예보 기반

Flow:
  1. 위치 + 날짜 선택
  2. 하루 전체 타임라인 (24h 조위 그래프 + 안전 오버레이)
  3. 시간 슬라이더로 진입 시각 선택
  4. 선택 시각 기준 상세 판정 카드
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from datetime import datetime, timedelta, date as date_type

sys.path.insert(0, os.path.dirname(__file__))
import fetch_weather
import predict as pred_module

st.set_page_config(
    page_title='갯벌 안전 예측',
    page_icon='🌊',
    layout='wide',
)


# 🌿 = 관측소 없는 갯벌 (임의 좌표 예측)  📡 = 조위관측소 위치 (관측 데이터 보유)
PREDEFINED = {
    '직접 입력': None,
    # ── 관측소 없는 갯벌 ──────────────────────────────────────
    '🌿 순천만 갯벌':        (34.90, 127.47),
    '🌿 벌교 갯벌 (꼬막 체험)': (34.84, 127.35),
    '🌿 여자만 갯벌':        (34.70, 127.60),
    '🌿 강진만 갯벌':        (34.60, 126.78),
    '🌿 해남 화원 갯벌':     (34.57, 126.60),
    '🌿 신안 증도 갯벌':     (35.00, 126.14),
    '🌿 무안 황토 갯벌':     (34.99, 126.44),
    '🌿 함평 돌머리해수욕장': (35.05, 126.42),
    # ── 조위관측소 위치 ──────────────────────────────────────
    '📡 목포 (조위관측소)':   (34.779722, 126.375556),
    '📡 여수 (조위관측소)':   (34.747222, 127.765556),
    '📡 완도 (조위관측소)':   (34.315556, 126.759722),
    '📡 진도 (조위관측소)':   (34.377778, 126.308611),
    '📡 고흥발포 (조위관측소)': (34.481111, 127.342778),
    '📡 흑산도 (조위관측소)': (34.684167, 125.435556),
}

COLOR_HEX = {'green': '#28a745', 'orange': '#fd7e14', 'red': '#dc3545'}
VERDICT_LABEL = {'green': '✅ 안전', 'orange': '⚠️ 주의', 'red': '🚫 위험'}


def _fmt_duration(minutes: int) -> str:
    if minutes < 60:
        return f'{minutes}분'
    h, m = divmod(minutes, 60)
    return f'{h}시간 {m}분' if m else f'{h}시간'


# ── 헤더 ─────────────────────────────────────────────────────────────────────
st.title('🌊 갯벌 안전 예측 서비스')
st.caption('전남 연안 — **관측소 없는 임의 갯벌도 예측 가능** | utide 천문조 + LightGBM 폭풍해일')

# ── STEP 1: 위치 + 날짜 선택 ─────────────────────────────────────────────────
with st.container():
    c1, c2, c3 = st.columns([2, 1.4, 1])

    with c1:
        location_choice = st.selectbox(
            '📍 갯벌 위치',
            list(PREDEFINED.keys()),
            help='🌿 관측소 없는 갯벌 — 모델이 임의 좌표 예측 | 📡 조위관측소 — 학습 데이터 보유 위치',
        )
        if PREDEFINED[location_choice] is not None:
            lat, lon = PREDEFINED[location_choice]
            if location_choice.startswith('🌿'):
                st.caption('🌿 관측소 없는 갯벌 — 가장 가까운 관측소 기상 데이터로 예측합니다')
            else:
                st.caption('📡 조위관측소 위치 — 학습 데이터가 있는 지점입니다')
        else:
            lat = st.number_input('위도 (°N)', value=34.90, min_value=33.0, max_value=36.5,
                                  step=0.001, format='%.4f')
            lon = st.number_input('경도 (°E)', value=126.11, min_value=124.0, max_value=130.0,
                                  step=0.001, format='%.4f')

    with c2:
        today = datetime.now().date()
        max_date = today + timedelta(days=3)
        selected_date = st.date_input(
            '📅 날짜',
            value=today,
            min_value=today,
            max_value=max_date,
            help='기상 예보 데이터는 오늘부터 최대 3일 후까지만 제공됩니다.',
        )

    with c3:
        st.write('')
        st.write('')
        run_btn = st.button('타임라인 보기 →', use_container_width=True, type='primary')

st.divider()

# ── STEP 2: 하루 타임라인 ────────────────────────────────────────────────────
if run_btn or 'daily_df' in st.session_state:

    # 날짜/위치 바뀌면 캐시 초기화
    cache_key = f'{lat}_{lon}_{selected_date}'
    if st.session_state.get('_cache_key') != cache_key:
        for k in ['daily_df', 'astro_24h', 'tide_24h', 'surge_now', 'surge_24h',
                  'weather_df', 'data_date', '_cache_key']:
            st.session_state.pop(k, None)

    if 'daily_df' not in st.session_state:
        with st.spinner('기상 데이터 취득 및 하루 조위 계산 중...'):
            try:
                weather_df, data_date = fetch_weather.fetch_all_stations()
                st.session_state['weather_df'] = weather_df
                st.session_state['data_date'] = data_date

                daily_df = pred_module.compute_daily_safety(lat, lon, selected_date)
                st.session_state['daily_df'] = daily_df

                # 24시간 천문조 + 시간별 폭풍해일 (각 시간의 Open-Meteo 예보로 개별 계산)
                base_dt = datetime.combine(selected_date, datetime.min.time())
                times_24h = pd.date_range(base_dt, periods=24, freq='h')
                astro_24h = pred_module.compute_astro_tide(lat, lon, times_24h)
                surge_24h = np.array([
                    pred_module.predict_surge(weather_df, t.to_pydatetime(), lat, lon)
                    for t in times_24h
                ])

                st.session_state['astro_24h'] = astro_24h
                st.session_state['tide_24h']  = astro_24h + surge_24h
                st.session_state['surge_24h'] = surge_24h
                st.session_state['_cache_key'] = cache_key

            except Exception as e:
                st.error(f'오류 발생: {e}')
                st.exception(e)
                st.stop()

    daily_df  = st.session_state['daily_df']
    astro_24h = st.session_state['astro_24h']
    tide_24h  = st.session_state['tide_24h']
    surge_24h = st.session_state.get('surge_24h', np.zeros(24))
    data_date = st.session_state.get('data_date', '')

    # ── 24시간 조위 그래프 + 안전 오버레이 ──────────────────────────────────
    date_str = selected_date.strftime('%m월 %d일')
    st.subheader(f'📅 {date_str} 하루 조위 타임라인')

    base_dt = datetime.combine(selected_date, datetime.min.time())
    times_24h_ts = pd.date_range(base_dt, periods=24, freq='h')

    fig = go.Figure()

    # 안전 등급별 배경 사각형 (vrect)
    color_rgba = {
        'green':  'rgba(40,167,69,0.18)',
        'orange': 'rgba(253,126,20,0.18)',
        'red':    'rgba(220,53,69,0.18)',
    }
    for _, row in daily_df.iterrows():
        hour = int(row['진입 시각'][:2])
        x0 = times_24h_ts[hour]
        x1 = times_24h_ts[hour] + timedelta(hours=1)
        fig.add_vrect(
            x0=x0, x1=x1,
            fillcolor=color_rgba[row['_color']],
            layer='below', line_width=0,
        )

    # 조위 곡선
    fig.add_trace(go.Scatter(
        x=times_24h_ts, y=tide_24h,
        name='예측 조위',
        line=dict(color='dodgerblue', width=2.5),
        fill='tozeroy', fillcolor='rgba(30,144,255,0.08)',
        hovertemplate='%{x|%H:%M}  %{y:.0f} cm<extra></extra>',
    ))

    # 현재 시각 마커 (오늘인 경우)
    if selected_date == today:
        now_ts = pd.Timestamp(datetime.now()).floor('h')
        fig.add_vline(x=now_ts, line_dash='dash', line_color='white',
                      annotation_text='현재', annotation_position='top right')

    fig.update_layout(
        xaxis=dict(
            title='시각',
            tickformat='%H시',
            dtick=3600000 * 2,  # 2시간 간격
        ),
        yaxis_title='조위 (cm)',
        height=300,
        margin=dict(l=50, r=20, t=20, b=40),
        legend=dict(orientation='h', y=1.1),
        showlegend=False,
    )

    # 범례 별도 표시
    legend_html = (
        '<div style="display:flex;gap:16px;font-size:13px;margin-bottom:6px;">'
        f'<span>🟢 안전 (3h 상승 &lt;50cm)</span>'
        f'<span>🟡 주의 (50~100cm)</span>'
        f'<span>🔴 위험 (&gt;100cm)</span>'
        '</div>'
    )
    st.markdown(legend_html, unsafe_allow_html=True)
    st.plotly_chart(fig, use_container_width=True)

    # ── STEP 3: 진입 시각 선택 슬라이더 ────────────────────────────────────
    st.subheader('⏰ 진입 시각 선택')

    default_hour = datetime.now().hour if selected_date == today else 9
    sel_hour = st.slider(
        '몇 시에 갯벌에 들어갈 계획인가요?',
        min_value=0, max_value=23, value=default_hour,
        format='%d시'
    )

    # ── STEP 4: 선택 시각 상세 판정 ─────────────────────────────────────────
    sel_row = daily_df.iloc[sel_hour]
    color   = sel_row['_color']
    rise_3h = sel_row['_rise']

    entry_time = datetime.combine(selected_date, datetime.min.time()).replace(hour=sel_hour)

    # 천문조 기준 안전 시간 계산
    times_3h = pd.date_range(entry_time, periods=19, freq='10min')
    astro_3h  = pred_module.compute_astro_tide(lat, lon, times_3h)
    safe_min, deadline = pred_module.compute_safe_window(astro_3h, entry_time)

    st.divider()

    # 판정 카드 (HTML 스타일)
    bg_map   = {'green': '#1a3a1f', 'orange': '#3a2a0a', 'red': '#3a0f0f'}
    icon_map = {'green': '🟢', 'orange': '🟡', 'red': '🔴'}
    card_html = f"""
    <div style="background:{bg_map[color]};border-radius:12px;padding:20px 24px;margin-bottom:16px;">
      <div style="font-size:28px;font-weight:700;margin-bottom:8px;">
        {icon_map[color]} {sel_hour:02d}:00 진입 — {VERDICT_LABEL[color]}
      </div>
      <div style="font-size:15px;color:#ccc;">
        향후 3시간 최대 조위 상승: <b style="color:white;">{rise_3h:+.0f} cm</b>
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    # 활동 가능 시간 / 복귀 시각
    col_a, col_b, col_c = st.columns(3)

    if color == 'green':
        col_a.metric('✅ 활동 가능 시간', _fmt_duration(safe_min) + ' 이상')
        col_b.metric('현재 조위', f'{tide_24h[sel_hour]:.0f} cm')
        col_c.metric('3시간 후 조위', f'{tide_24h[min(sel_hour+3, 23)]:.0f} cm')
        st.success(f'🕒 **{sel_hour:02d}:00에 들어가면 {_fmt_duration(safe_min)} 이상 안전하게 활동 가능합니다.**')
    elif color == 'orange':
        deadline_str = deadline.strftime('%H:%M')
        col_a.metric('⚠️ 권장 활동 시간', _fmt_duration(safe_min))
        col_b.metric('복귀 권장 시각', deadline_str)
        col_c.metric('현재 조위', f'{tide_24h[sel_hour]:.0f} cm')
        st.warning(f'⚠️ **{deadline_str}까지 복귀를 권장합니다.** 짧은 활동만 가능합니다.')
    else:
        col_a.metric('🚫 활동 불가', '진입 위험')
        col_b.metric('3h 조위 상승', f'{rise_3h:+.0f} cm')
        col_c.metric('현재 조위', f'{tide_24h[sel_hour]:.0f} cm')
        st.error('🚫 **이 시간대에는 갯벌 진입을 삼가세요.** 조위가 빠르게 상승합니다.')

    # 폭풍해일 경고 (오늘 + 추정값이 클 때)
    surge_at_sel = float(surge_24h[sel_hour])
    if abs(surge_at_sel) > 20:
        st.warning(
            f'⚠️ **폭풍해일 주의**: {sel_hour:02d}시 기상 조건에서 약 {abs(surge_at_sel):.0f}cm의 추가 해수면 변동 예측 (AI 추정, 참고용)'
        )

    # ── 선택 시각 주변 6시간 상세 조위 그래프 ──────────────────────────────
    with st.expander('📈 선택 시각 기준 6시간 상세 조위 보기', expanded=False):
        times_6h = pd.date_range(entry_time, periods=37, freq='10min')
        astro_6h = pred_module.compute_astro_tide(lat, lon, times_6h)
        # 시간별 surge 계산 후 10분 간격으로 보간
        _weather_df = st.session_state['weather_df']
        _hours_6h = pd.date_range(entry_time, periods=7, freq='h')
        _surge_hrs = np.array([
            pred_module.predict_surge(_weather_df, t.to_pydatetime(), lat, lon)
            for t in _hours_6h
        ])
        surge_6h = np.interp(np.arange(37), np.arange(7) * 6, _surge_hrs)
        tide_6h  = astro_6h + surge_6h

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=times_6h, y=astro_6h, name='천문조',
            line=dict(color='royalblue', dash='dot', width=1.5),
        ))
        fig2.add_trace(go.Scatter(
            x=times_6h, y=tide_6h, name='예측 조위',
            line=dict(color='dodgerblue', width=2.5),
            fill='tonexty', fillcolor='rgba(30,144,255,0.1)',
        ))
        fig2.add_vline(
            x=pd.Timestamp(entry_time), line_dash='dash', line_color='white',
            annotation_text=f'진입 {sel_hour:02d}:00', annotation_position='top right',
        )
        if deadline < times_6h[-1]:
            fig2.add_vline(
                x=pd.Timestamp(deadline), line_dash='dot', line_color='orange',
                annotation_text=f'복귀 권장 {deadline.strftime("%H:%M")}',
                annotation_position='top left',
            )
        fig2.update_layout(
            xaxis=dict(title='시각', tickformat='%H:%M'),
            yaxis_title='조위 (cm)',
            height=280,
            margin=dict(l=40, r=20, t=20, b=40),
            legend=dict(orientation='h', y=1.12),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── 기상 현황 / 메타 정보 ────────────────────────────────────────────────
    near = pred_module.nearest_station(lat, lon)
    dist_km = pred_module._haversine_km(
        lat, lon,
        pred_module.STATIONS[near]['lat'],
        pred_module.STATIONS[near]['lon'],
    )
    st.caption(
        f'🗺️ 천문조 기준 관측소: **{near}** ({dist_km:.1f} km) | '
        f'AI 모델: LightGBM (LOSO 조위 R²=0.936) | '
        f'기상 예보: {data_date}'
    )

else:
    # 초기 화면
    st.markdown("""
    ### 서비스 소개

    | 기능 | 내용 |
    |------|------|
    | 📍 임의 좌표 | **관측소 없는 갯벌**도 위도·경도만 입력하면 예측 |
    | 📅 하루 타임라인 | 오늘 하루 어느 시간대가 안전한지 한눈에 파악 |
    | ⏱️ 활동 가능 시간 | 선택 시각 기준 복귀 권장 시각 자동 계산 |
    | 🌊 천문조 예측 | utide 조화상수로 미래 조위 계산 |
    | 🤖 폭풍해일 예측 | Open-Meteo 예보 6개 지점 + LightGBM AI (시간별 갱신) |

    > 위에서 **위치**와 **날짜**를 선택한 뒤 **타임라인 보기 →** 버튼을 누르세요.

    > 이 서비스는 국립목포대학교 해상풍력AI소프트웨어프로젝트Lab 수업 프로젝트입니다.
    > 실제 갯벌 진입 시 기상청·해경의 공식 예보를 반드시 확인하세요.
    """)

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption('국립목포대학교 AI소프트웨어프로젝트Lab | 4팀 (장성호·최연경·유동석) | 지도교수: 조용호')
