"""Home page of the Streamlit app.  Run with:  streamlit run app.py"""
import streamlit as st

from app_utils import load_data, load_meta, load_results, sidebar_note

st.set_page_config(page_title='Chicago Crash Injury Predictor', page_icon='🚦', layout='wide')

st.title('🚦 Chicago Crash Injury Predictor')
st.markdown(
    'Can we tell, **at the moment a crash is reported**, whether anyone was injured? '
    'This app walks through the full pipeline built in the coursework notebook: '
    'data exploration, preprocessing choices, model training, live prediction and evaluation.'
)

df = load_data()
meta = load_meta()
res = load_results()['test'].set_index('model')
final = res.loc[f"{meta['model_name']} @tuned"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric('Crashes analysed', f'{len(df):,}')
c2.metric('Injury rate', f"{df.injury.mean():.1%}")
c3.metric('Final model', meta['model_name'])
c4.metric('Test recall (injuries caught)', f"{final['recall_TPR']:.1%}")
c5.metric('Test ROC-AUC', f"{final['ROC_AUC']:.3f}")

st.subheader('Pages')
st.markdown(
    """
| Page | What you can do |
|---|---|
| **📊 Data Exploration** | Dashboard of crashes and injury rates by time, place and conditions, with filters |
| **🧹 Preprocessing** | See the leakage audit, data-error corrections, scaling and encoding choices |
| **🏋️ Model Training** | Train Logistic Regression, Decision Tree, Random Forest or XGBoost with your own hyperparameters |
| **🔮 Predict** | Describe a crash and get the injury probability from the final model |
| **📈 Evaluation** | Compare all tuned models on the held-out test period; move the decision threshold |
"""
)

st.subheader('Data and split')
st.markdown(
    f"""
* **Sources:** *Traffic Crashes – Crashes* and *Traffic Crashes – People* (City of Chicago Data Portal), joined on `CRASH_RECORD_ID`;
  people are aggregated to crash level (counts of drivers, passengers, pedestrians, cyclists, driver age, behaviour flags).
* **Target:** `injury = 1` if at least one person was injured.
* **Temporal split:** train {meta['train_period']} · validation {meta['val_period']} · test {meta['test_period']}.
"""
)
st.dataframe(df.groupby('split', sort=False).agg(rows=('injury', 'size'), injury_rate=('injury', 'mean'))
             .style.format({'rows': '{:,}', 'injury_rate': '{:.1%}'}))
sidebar_note()
