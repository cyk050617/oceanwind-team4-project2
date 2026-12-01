"""
6개 관측소별 utide 조화상수 계산 → data/utide_coefs/ 에 저장

학습 데이터의 1시간 리샘플 조위로 solve → pickle 저장
나중에 app.py 에서 로드해 reconstruct로 임의 시각 천문조 계산
"""
import os
import pickle
import pandas as pd
import utide

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE, '..', 'project1', 'modeling', 'data', 'resampled_1h', 'train_1h.parquet')
OUT_DIR    = os.path.join(BASE, 'data', 'utide_coefs')
os.makedirs(OUT_DIR, exist_ok=True)

train = pd.read_parquet(TRAIN_PATH)

for st, grp in train.groupby('station'):
    grp = grp.sort_values('관측시간').reset_index(drop=True)
    lat = grp['lat'].iloc[0]
    valid = grp['조위(cm)'].notna() & grp['천문조(cm)'].notna()
    # 천문조로 solve (실측 조위 대신 천문조 사용 → 폭풍해일 제거된 순수 천문조)
    sub = grp[valid].copy()
    print(f'{st}: solve ({len(sub):,}행, lat={lat:.4f})...')
    coef = utide.solve(
        sub['관측시간'],
        sub['천문조(cm)'].values,
        lat=lat,
        method='ols',
        conf_int='linear',
        verbose=False,
    )
    out_path = os.path.join(OUT_DIR, f'{st}.pkl')
    with open(out_path, 'wb') as f:
        pickle.dump({'coef': coef, 'lat': lat}, f)
    print(f'  → 저장: {out_path}')

print('\n완료 — 6개 관측소 utide 계수 저장됨')
