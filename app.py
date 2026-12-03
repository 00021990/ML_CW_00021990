"""Home page of the Streamlit app.  Run with:  streamlit run app.py"""
import streamlit as st

from app_utils import load_data, sidebar_note

st.set_page_config(page_title='Chicago Crash Injury Predictor', page_icon='🚦', layout='wide')

st.title('🚦 Chicago Crash Injury Predictor')
st.markdown('Can we tell, **at the moment a crash is reported**, whether anyone was injured?')

df = load_data()
st.write(f'Loaded **{len(df):,}** crashes with **{df.shape[1]}** columns.')
st.dataframe(df.head(20), width='stretch')
sidebar_note()
