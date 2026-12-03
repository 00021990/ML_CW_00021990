"""Compare tuned models on the held-out test period."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_curve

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

st.subheader('Threshold explorer')
m = st.selectbox('Model', models, index=models.index(meta['model_name']))
thr = st.slider('Threshold', 0.05, 0.95, float(round(meta['thresholds'][m], 2)), 0.01)
yp = (pred[m].values >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, yp).ravel()
k = st.columns(5)
k[0].metric('Recall', f'{tp / (tp + fn):.3f}'); k[1].metric('Precision', f'{precision_score(y, yp, zero_division=0):.3f}')
k[2].metric('F1', f'{f1_score(y, yp):.3f}'); k[3].metric('Specificity', f'{tn / (tn + fp):.3f}')
k[4].metric('Crashes flagged', f'{yp.mean():.1%}')
c3, c4 = st.columns(2)
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=['Actual: no injury', 'Actual: injury'], columns=['Pred: no injury', 'Pred: injury'])
c3.plotly_chart(px.imshow(cm, text_auto=',', color_continuous_scale='Blues', title=f'Confusion matrix @ {thr:.2f}'), width='stretch')
grid = np.linspace(0.05, 0.95, 91)
curve = pd.DataFrame({'threshold': grid,
                      'recall': [recall_score(y, (pred[m] >= g).astype(int)) for g in grid],
                      'precision': [precision_score(y, (pred[m] >= g).astype(int), zero_division=0) for g in grid]})
curve['F1'] = 2 * curve.recall * curve.precision / (curve.recall + curve.precision + 1e-12)
fig = px.line(curve, x='threshold', y=['recall', 'precision', 'F1'], title='Metrics vs threshold')
fig.add_vline(x=thr, line_dash='dash')
c4.plotly_chart(fig, width='stretch')

st.subheader(f"What drives {meta['model_name']}? (permutation importance)")
imp = res['importance'].head(20).reset_index().rename(columns={'index': 'feature'})
st.plotly_chart(px.bar(imp.iloc[::-1], x='pr_auc_drop', y=imp.columns[0], orientation='h', height=550,
                       labels={'pr_auc_drop': 'drop in PR-AUC when shuffled'}), width='stretch')
