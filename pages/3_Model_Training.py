"""Train a model live with user-chosen hyperparameters."""
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)

from app_utils import build_pipeline, load_data, load_meta, sidebar_note

st.set_page_config(page_title='Model Training', page_icon='🏋️', layout='wide')
st.title('🏋️ Train a Model')
st.markdown('Pick an algorithm and its hyperparameters. The model is trained on a random sample of the **training + validation '
            'period** (Jan 2025 – Aug 2026) and scored on the **test period** (Sep – Dec 2026), exactly like in the notebook.')

df = load_data()
meta = load_meta()
sidebar_note()

# Algorithm choice sits outside the form so its hyperparameter widgets update immediately
model_name = st.selectbox('Algorithm', ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost'])
with st.form('train'):
    c1, c2 = st.columns([1, 2])
    n_train = c1.select_slider('Training sample size', [10_000, 20_000, 40_000, 80_000], value=20_000)
    params = {}
    with c2:
        st.markdown(f'**Hyperparameters — {model_name}**')
        if model_name == 'Logistic Regression':
            params['C'] = st.select_slider('C (inverse regularisation strength)', [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
        elif model_name == 'Decision Tree':
            params['max_depth'] = st.slider('max_depth', 2, 30, 10)
            params['min_samples_leaf'] = st.slider('min_samples_leaf', 1, 500, 100)
            params['criterion'] = st.radio('criterion', ['gini', 'entropy'], horizontal=True)
        elif model_name == 'Random Forest':
            params['n_estimators'] = st.slider('n_estimators', 20, 300, 100, step=20)
            params['max_depth'] = st.slider('max_depth', 2, 30, 15)
            params['min_samples_leaf'] = st.slider('min_samples_leaf', 1, 100, 10)
            params['max_features'] = st.radio('max_features', ['sqrt', 'log2'], horizontal=True)
        else:
            params['n_estimators'] = st.slider('n_estimators', 50, 600, 300, step=50)
            params['max_depth'] = st.slider('max_depth', 2, 10, 6)
            params['learning_rate'] = st.select_slider('learning_rate', [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
    submitted = st.form_submit_button('Train model', type='primary')

if submitted:
    trval = df[df.split != 'test'].sample(n_train, random_state=42)
    test = df[df.split == 'test']
    X, y = trval[meta['features']], trval.injury
    spw = (y == 0).sum() / (y == 1).sum()
    pipe = build_pipeline(model_name, params, meta['cat_features'], meta['num_features'], spw)
    t0 = time.time()
    with st.spinner('Training...'):
        pipe.fit(X, y)
        proba = pipe.predict_proba(test[meta['features']])[:, 1]
    st.session_state['trained'] = dict(name=model_name, params=params, n=n_train, proba=proba, y=test.injury.values, secs=time.time() - t0)

if 'trained' in st.session_state:
    t = st.session_state['trained']
    y, proba = t['y'], t['proba']
    st.success(f"Trained {t['name']} on {t['n']:,} crashes in {t['secs']:.1f}s — params {t['params']}")
    thr = st.slider('Decision threshold', 0.05, 0.95, 0.5, 0.01)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    m = st.columns(6)
    m[0].metric('ROC-AUC', f'{roc_auc_score(y, proba):.3f}')
    m[1].metric('PR-AUC', f'{average_precision_score(y, proba):.3f}')
    m[2].metric('Recall', f'{recall_score(y, pred):.3f}')
    m[3].metric('Precision', f'{precision_score(y, pred, zero_division=0):.3f}')
    m[4].metric('F1', f'{f1_score(y, pred):.3f}')
    m[5].metric('Specificity', f'{tn / (tn + fp):.3f}')
    c1, c2 = st.columns(2)
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=['Actual: no injury', 'Actual: injury'], columns=['Pred: no injury', 'Pred: injury'])
    c1.plotly_chart(px.imshow(cm, text_auto=',', color_continuous_scale='Blues', title='Confusion matrix (test period)'),
                    width='stretch')
    p, r, _ = precision_recall_curve(y, proba)
    fig = go.Figure(go.Scatter(x=r, y=p, mode='lines', name='model'))
    fig.add_hline(y=y.mean(), line_dash='dash', annotation_text='no-skill')
    fig.update_layout(title='Precision–Recall curve', xaxis_title='Recall', yaxis_title='Precision')
    c2.plotly_chart(fig, width='stretch')
    st.caption('Compare with the fully tuned models (trained on all ~180k crashes) on the Evaluation page.')
