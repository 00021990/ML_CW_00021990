"""Explains and demonstrates the preprocessing choices."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler

from app_utils import load_data, load_meta, sidebar_note

st.set_page_config(page_title='Preprocessing', page_icon='🧹', layout='wide')
st.title('🧹 Preprocessing Choices')
df = load_data()
meta = load_meta()
sidebar_note()

st.header('1. Leakage audit — what was removed and why')
st.markdown('A feature is allowed only if it is **known when the crash is reported**. These columns were removed:')
st.table(pd.DataFrame([
    ['CRASH_TYPE', '"Injury and/or tow" vs "no injury / drive away" — only 3 injury crashes labelled "no injury". It *is* the label.'],
    ['MOST_SEVERE_INJURY, INJURIES_*', 'Define the target.'],
    ['REPORT_TYPE', 'Desk report = people walked away; known only after the outcome.'],
    ['DAMAGE, DATE_POLICE_NOTIFIED, PHOTOS/STATEMENTS_TAKEN_I', 'Assessed or recorded after the event.'],
    ['People: INJURY_CLASSIFICATION, HOSPITAL, EMS_*, AIRBAG_DEPLOYED, EJECTION, BAC_RESULT, "REMOVED BY EMS"', 'Consequences of the injury, not causes.'],
    ['IDs, street number/name, beat, LOCATION', 'Identifiers / duplicates of latitude & longitude.'],
], columns=['Column(s)', 'Reason']))

st.header('2. Correcting erroneous data')
c1, c2 = st.columns(2)
c1.markdown('**Posted speed limit** — values that are not multiples of 5 between 5 and 70 mph (0, 1, 3, 6, 9, 12 …) were set to missing '
            'and imputed with the median (30 mph).')
c1.plotly_chart(px.histogram(df, x='POSTED_SPEED_LIMIT', nbins=30, title='Speed limit after correction'), width='stretch')
c2.markdown('**Coordinates** — latitude/longitude of 0 (missing location) were set to missing. **Ages** of 0 or >100 in the People '
            'table were set to missing before aggregating.')
c2.plotly_chart(px.histogram(df, x='drv_age_mean', nbins=50, title='Mean driver age per crash (after correction)'), width='stretch')
st.markdown('**Indicator flags** (`HIT_AND_RUN_I`, `DOORING_I`, `WORK_ZONE_I`, …) are filled only when the answer is "Y", '
            'so missing was recoded as 0. **"UNKNOWN"** levels in condition columns were treated as missing and imputed with the mode.')

st.header('3. Missing values')
miss = df[meta['features']].isna().mean().sort_values(ascending=False)
miss = miss[miss > 0].rename('share missing').reset_index().rename(columns={'index': 'feature'})
st.plotly_chart(px.bar(miss, x='share missing', y='feature', orientation='h', height=450).update_xaxes(tickformat='.0%'),
                width='stretch')
st.markdown('Numeric features → **median** (robust to the right skew); categorical → **most frequent**. Imputers are fitted on the '
            'training period only, inside the pipeline.')

st.header('4. Scaling — try it')
feat = st.selectbox('Numeric feature', ['POSTED_SPEED_LIMIT', 'drv_age_mean', 'n_people', 'dist_loop_km', 'NUM_UNITS'])
scaler_name = st.radio('Scaler', ['StandardScaler (used)', 'MinMaxScaler', 'RobustScaler'], horizontal=True)
x = df[[feat]].dropna().sample(20000, random_state=0)
scaler = {'StandardScaler (used)': StandardScaler(), 'MinMaxScaler': MinMaxScaler(), 'RobustScaler': RobustScaler()}[scaler_name]
xs = scaler.fit_transform(x).ravel()
c3, c4 = st.columns(2)
c3.plotly_chart(px.histogram(x, x=feat, nbins=50, title='Original'), width='stretch')
c4.plotly_chart(px.histogram(xs, nbins=50, title=f'After {scaler_name.split()[0]}'), width='stretch')
st.caption(f'Mean {xs.mean():.3f}, std {xs.std():.3f}, min {xs.min():.3f}, max {xs.max():.3f}. '
           'Scaling matters for Logistic Regression (regularisation and gradient steps); tree models ignore it.')

st.header('5. Encoding categorical features')
cat = st.selectbox('Categorical feature', meta['cat_features'])
vc = df[cat].value_counts(dropna=False)
c5, c6 = st.columns(2)
c5.markdown(f'**{df[cat].nunique()} levels.** One-hot encoding (Logistic Regression) creates one 0/1 column per level; levels with fewer '
            'than 50 crashes are grouped as "infrequent". Tree models use ordinal codes instead (dense, fast, splits still work).')
c5.dataframe(vc.rename('crashes').to_frame().head(15), width='stretch')
c6.markdown('Example — first 5 rows one-hot encoded:')
c6.dataframe(pd.get_dummies(df[cat].head(5), dtype=int), width='stretch')

st.header('6. Feature engineering')
st.table(pd.DataFrame([
    ['People aggregates', 'n_people, n_drivers, n_passengers, n_pedestrians, n_cyclists, driver age mean/min/max, young/senior/male drivers, impaired, fatigued, no restraint, speeding, disregarded control, distracted, vision obscured, out-of-state licence'],
    ['vulnerable_user', '1 if any pedestrian or cyclist was involved'],
    ['is_weekend, is_night, rush_hour', 'Time-of-week patterns'],
    ['hour_sin, hour_cos', 'Cyclical hour so 23:00 and 00:00 are close'],
    ['dist_loop_km', 'Distance from downtown (the Loop): proxy for road type and congestion'],
], columns=['Feature', 'Meaning']))

st.header('7. Temporal split')
split = df.groupby('split', sort=False).agg(rows=('injury', 'size'), injury_rate=('injury', 'mean'),
                                           start=('CRASH_DATE', 'min'), end=('CRASH_DATE', 'max')).reset_index()
st.dataframe(split, width='stretch')
st.markdown('Training on the past and testing on the most recent months mimics real use and avoids leaking future patterns into training.')
