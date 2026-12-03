"""Compare tuned models on the held-out test period."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from app_utils import load_meta, load_results, sidebar_note

st.set_page_config(page_title='Evaluation', page_icon='📈', layout='wide')
st.title('📈 Model Evaluation (test period Sep – Dec 2026)')
meta = load_meta()
res = load_results()
sidebar_note()

st.subheader('Hyperparameter tuning (validation PR-AUC)')
st.dataframe(res['tuning'], width='stretch', hide_index=True)
with st.expander('All grid-search candidates'):
    st.dataframe(res['grid'], width='stretch', hide_index=True)

st.subheader('Test-set metrics')
cols = ['model', 'threshold', 'recall_TPR', 'specificity_TNR', 'precision', 'F1', 'G_mean', 'ROC_AUC', 'PR_AUC', 'Brier', 'accuracy']
view = st.radio('Show', ['tuned thresholds', 'threshold 0.5', 'all'], horizontal=True)
t = res['test'][cols]
if view == 'tuned thresholds':
    t = t[t.model.str.contains('tuned|Dummy')]
elif view == 'threshold 0.5':
    t = t[t.model.str.contains('0.5|Dummy')]
st.dataframe(t.style.format({c: '{:.3f}' for c in cols[1:]}).highlight_max(subset=['recall_TPR', 'F1', 'G_mean', 'ROC_AUC', 'PR_AUC'], color='#c7e9c0')
             .highlight_min(subset=['Brier'], color='#c7e9c0'), width='stretch', hide_index=True)
st.info(f"**Final model: {meta['model_name']}** — best validation PR-AUC. Note that the dummy model has high accuracy "
        'but recall 0: accuracy is misleading for this imbalanced problem.')

pred = res['pred']
models = [c for c in pred.columns if c not in ('y_true', 'Dummy (majority)')]
y = pred.y_true.values

c1, c2 = st.columns(2)
roc, prc = go.Figure(), go.Figure()
for m in models:
    fpr, tpr, _ = roc_curve(y, pred[m]); roc.add_trace(go.Scatter(x=fpr, y=tpr, name=m, mode='lines'))
    p, r, _ = precision_recall_curve(y, pred[m]); prc.add_trace(go.Scatter(x=r, y=p, name=m, mode='lines'))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='random', line=dict(dash='dash', color='grey')))
roc.update_layout(title='ROC curves', xaxis_title='False positive rate', yaxis_title='True positive rate')
prc.add_hline(y=y.mean(), line_dash='dash', annotation_text='no-skill')
prc.update_layout(title='Precision–Recall curves', xaxis_title='Recall', yaxis_title='Precision')
c1.plotly_chart(roc, width='stretch'); c2.plotly_chart(prc, width='stretch')
