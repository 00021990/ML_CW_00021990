"""Inference with the final tuned model."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_utils import load_data, load_meta, load_model, sidebar_note

st.set_page_config(page_title='Predict', page_icon='🔮', layout='wide')
st.title('🔮 Predict Injury Risk for a New Crash')

df = load_data()
meta = load_meta()
model = load_model()
sidebar_note()
st.markdown(f"Model: **{meta['model_name']}** (tuned, trained on Jan 2025 – Aug 2026). Decision threshold: **{meta['threshold']:.2f}** "
            '(chosen to maximise F1 on the validation period). Fields you do not set use the most common / median value.')

defaults = {c: df[c].mode().iloc[0] for c in meta['cat_features']}
defaults.update({c: float(df[c].median()) for c in meta['num_features']})


def options(col, top=None):
    vc = df[col].value_counts()
    return list(vc.index[:top] if top else vc.index)


with st.form('predict'):
    st.subheader('Crash circumstances')
    c1, c2, c3 = st.columns(3)
    first_type = c1.selectbox('First crash type', options('FIRST_CRASH_TYPE'))
    cause = c1.selectbox('Primary contributory cause', options('PRIM_CONTRIBUTORY_CAUSE'))
    control = c1.selectbox('Traffic control device', options('TRAFFIC_CONTROL_DEVICE'))
    speed = c2.select_slider('Posted speed limit (mph)', [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55], value=30)
    units = c2.slider('Vehicles / units involved', 1, 8, 2)
    trafficway = c2.selectbox('Trafficway type', options('TRAFFICWAY_TYPE'))
    weather = c3.selectbox('Weather', options('WEATHER_CONDITION'))
    lighting = c3.selectbox('Lighting', options('LIGHTING_CONDITION'))
    surface = c3.selectbox('Road surface', options('ROADWAY_SURFACE_COND'))

    st.subheader('When and where')
    c4, c5, c6 = st.columns(3)
    hour = c4.slider('Hour of day', 0, 23, 17)
    dow = c4.selectbox('Day of week', ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'], index=5)
    month = c4.slider('Month', 1, 12, 10)
    lat = c5.number_input('Latitude', 41.64, 42.03, 41.8781, format='%.4f')
    lon = c5.number_input('Longitude', -87.94, -87.52, -87.6298, format='%.4f')
    intersection = c6.checkbox('Intersection related')
    hit_run = c6.checkbox('Hit and run')

    st.subheader('People involved')
    c7, c8, c9 = st.columns(3)
    drivers = c7.slider('Drivers', 0, 6, 2)
    passengers = c7.slider('Passengers', 0, 10, 0)
    peds = c8.slider('Pedestrians', 0, 5, 0)
    cyclists = c8.slider('Cyclists', 0, 3, 0)
    age = c9.slider('Mean driver age', 16, 90, 38)
    impaired = c9.checkbox('Any driver impaired (alcohol/drugs)')
    no_restraint = c9.checkbox('Someone not using seat belt / helmet')
    speeding = c9.checkbox('Driver too fast for conditions')
    go_btn = st.form_submit_button('Predict', type='primary')

if go_btn:
    row = dict(defaults)
    dow_num = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday'].index(dow) + 1
    row.update({
        'FIRST_CRASH_TYPE': first_type, 'PRIM_CONTRIBUTORY_CAUSE': cause, 'TRAFFIC_CONTROL_DEVICE': control, 'TRAFFICWAY_TYPE': trafficway,
        'WEATHER_CONDITION': weather, 'LIGHTING_CONDITION': lighting, 'ROADWAY_SURFACE_COND': surface,
        'POSTED_SPEED_LIMIT': speed, 'NUM_UNITS': units, 'CRASH_HOUR': hour, 'CRASH_DAY_OF_WEEK': dow_num, 'CRASH_MONTH': month,
        'LATITUDE': lat, 'LONGITUDE': lon, 'INTERSECTION_RELATED_I': int(intersection), 'HIT_AND_RUN_I': int(hit_run),
        'n_drivers': drivers, 'n_passengers': passengers, 'n_pedestrians': peds, 'n_cyclists': cyclists,
        'n_people': drivers + passengers + peds + cyclists, 'drv_age_mean': age, 'drv_age_min': age, 'drv_age_max': age,
        'any_young_driver': int(age < 25), 'any_senior_driver': int(age >= 65), 'any_impaired': int(impaired),
        'n_no_restraint': int(no_restraint), 'any_speeding_action': int(speeding),
        # engineered features, computed exactly as in the notebook
        'is_weekend': int(dow_num in (1, 7)), 'is_night': int(hour >= 21 or hour <= 5),
        'rush_hour': int((7 <= hour <= 9 or 16 <= hour <= 18) and dow_num not in (1, 7)),
        'hour_sin': np.sin(2 * np.pi * hour / 24), 'hour_cos': np.cos(2 * np.pi * hour / 24),
        'dist_loop_km': float(np.sqrt(((lat - 41.8781) * 111) ** 2 + ((lon + 87.6298) * 83) ** 2)),
        'vulnerable_user': int(peds + cyclists > 0),
    })
    X = pd.DataFrame([row])[meta['features']]
    p = float(model.predict_proba(X)[0, 1])
    flagged = p >= meta['threshold']
    c1, c2 = st.columns([1, 1])
    fig = go.Figure(go.Indicator(mode='gauge+number', value=p * 100, number={'suffix': '%'},
                                 title={'text': 'Model injury score'},
                                 gauge={'axis': {'range': [0, 100]}, 'bar': {'color': '#d62728' if flagged else '#1f77b4'},
                                        'threshold': {'line': {'color': 'black', 'width': 4}, 'value': meta['threshold'] * 100}}))
    c1.plotly_chart(fig, width='stretch')
    with c2:
        st.markdown('### ' + ('🚑 Likely injury crash — prioritise response' if flagged else '✅ Likely no-injury crash'))
        st.markdown(f"Score **{p:.1%}** vs threshold **{meta['threshold']:.1%}**. Base rate across all crashes: {df.injury.mean():.1%}.")
        st.caption('The score comes from a class-weighted model, so it ranks risk well but overstates the absolute probability. '
                   'Use it to prioritise, not as a calibrated probability.')
