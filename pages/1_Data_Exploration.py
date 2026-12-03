"""Interactive EDA dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st

from app_utils import load_data, sidebar_note

st.set_page_config(page_title='Data Exploration', page_icon='📊', layout='wide')
st.title('📊 Data Exploration Dashboard')

df = load_data()

# ---- Filters ---------------------------------------------------------------
st.sidebar.header('Filters')
date_min, date_max = df.CRASH_DATE.min().date(), df.CRASH_DATE.max().date()
dates = st.sidebar.date_input('Date range', (date_min, date_max), min_value=date_min, max_value=date_max)
weather = st.sidebar.multiselect('Weather', sorted(df.WEATHER_CONDITION.dropna().unique()))
lighting = st.sidebar.multiselect('Lighting', sorted(df.LIGHTING_CONDITION.dropna().unique()))
vulnerable_only = st.sidebar.checkbox('Only crashes with pedestrians / cyclists')

f = df
if isinstance(dates, tuple) and len(dates) == 2:
    f = f[(f.CRASH_DATE.dt.date >= dates[0]) & (f.CRASH_DATE.dt.date <= dates[1])]
if weather:
    f = f[f.WEATHER_CONDITION.isin(weather)]
if lighting:
    f = f[f.LIGHTING_CONDITION.isin(lighting)]
if vulnerable_only:
    f = f[f.vulnerable_user == 1]
sidebar_note()

if f.empty:
    st.warning('No crashes match these filters.'); st.stop()

# ---- KPI row ----------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric('Crashes', f'{len(f):,}')
k2.metric('Injury crashes', f'{int(f.injury.sum()):,}')
k3.metric('Injury rate', f'{f.injury.mean():.1%}', delta=f'{(f.injury.mean() - df.injury.mean()) * 100:+.1f} pp vs all',
          delta_color='inverse')
k4.metric('Fatal crashes', f"{int((f.MOST_SEVERE_INJURY == 'FATAL').sum()):,}")

(tab1,) = st.tabs(['Time'])

with tab1:
    monthly = f.set_index('CRASH_DATE').resample('MS').agg(crashes=('injury', 'size'), injury_rate=('injury', 'mean')).reset_index()
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(monthly, x='CRASH_DATE', y='crashes', title='Crashes per month'), width='stretch')
    c2.plotly_chart(px.line(monthly, x='CRASH_DATE', y='injury_rate', markers=True, title='Injury rate per month')
                    .update_yaxes(tickformat='.0%'), width='stretch')
    hour = f.groupby('CRASH_HOUR').agg(crashes=('injury', 'size'), injury_rate=('injury', 'mean')).reset_index()
    days = {1: 'Sun', 2: 'Mon', 3: 'Tue', 4: 'Wed', 5: 'Thu', 6: 'Fri', 7: 'Sat'}
    heat = f.assign(day=f.CRASH_DAY_OF_WEEK.map(days)).pivot_table(index='day', columns='CRASH_HOUR', values='injury', aggfunc='mean')
    heat = heat.reindex(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'])
    c3, c4 = st.columns(2)
    c3.plotly_chart(px.bar(hour, x='CRASH_HOUR', y='crashes', color='injury_rate', color_continuous_scale='Reds',
                           title='Crashes by hour (colour = injury rate)'), width='stretch')
    c4.plotly_chart(px.imshow(heat, color_continuous_scale='Reds', aspect='auto', title='Injury rate: day × hour',
                              labels={'color': 'injury rate'}), width='stretch')
