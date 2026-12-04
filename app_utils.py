"""Shared helpers for the Streamlit app: cached loading of data, model and results."""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
DATA = ROOT / 'data' / 'processed' / 'crashes_model_ready.parquet'
MODELS = ROOT / 'models'

TRAIN_END, VAL_END = '2026-07-01', '2026-09-01'


@st.cache_data(show_spinner='Loading crash data...')
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA)
    df['CRASH_DATE'] = pd.to_datetime(df['CRASH_DATE'])
    df['split'] = 'train'
    df.loc[df.CRASH_DATE >= TRAIN_END, 'split'] = 'validation'
    df.loc[df.CRASH_DATE >= VAL_END, 'split'] = 'test'
    return df


@st.cache_data
def load_meta() -> dict:
    return json.loads((MODELS / 'model_meta.json').read_text())


@st.cache_resource(show_spinner='Loading model...')
def load_model():
    """Rebuild the final pipeline: the fitted preprocessor (joblib) + the XGBoost model saved in XGBoost's
    native JSON format, which is portable across operating systems and Python versions (pickled boosters are not)."""
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier
    pre = joblib.load(MODELS / 'final_preprocessor.joblib')
    clf = XGBClassifier()
    clf.load_model(MODELS / 'final_xgb_model.json')
    return Pipeline([('pre', pre), ('model', clf)])


@st.cache_data
def load_results():
    return {
        'test': pd.read_csv(MODELS / 'test_results.csv'),
        'tuning': pd.read_csv(MODELS / 'tuning_results.csv'),
        'grid': pd.read_csv(MODELS / 'grid_details.csv'),
        'pred': pd.read_parquet(MODELS / 'test_predictions.parquet'),
        'importance': pd.read_csv(MODELS / 'permutation_importance.csv', index_col=0),
    }


def build_pipeline(model_name: str, params: dict, cat_features: list, num_features: list, scale_pos_weight: float = 1.0):
    """Same preprocessing as the notebook: one-hot + scaling for the linear model, ordinal codes for trees."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    if model_name == 'Logistic Regression':
        pre = ColumnTransformer([
            ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num_features),
            ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('onehot', OneHotEncoder(handle_unknown='infrequent_if_exist', min_frequency=50))]), cat_features)])
        model = LogisticRegression(max_iter=3000, class_weight='balanced', **params)
    else:
        pre = ColumnTransformer([
            ('num', SimpleImputer(strategy='median'), num_features),
            ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                              ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), cat_features)])
        if model_name == 'Decision Tree':
            model = DecisionTreeClassifier(class_weight='balanced', random_state=42, **params)
        elif model_name == 'Random Forest':
            model = RandomForestClassifier(class_weight='balanced_subsample', n_jobs=-1, random_state=42, **params)
        else:
            model = XGBClassifier(scale_pos_weight=scale_pos_weight, subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                                  eval_metric='aucpr', n_jobs=-1, random_state=42, **params)
    return Pipeline([('pre', pre), ('model', model)])


def sidebar_note():
    st.sidebar.markdown('---')
    st.sidebar.caption('Data: City of Chicago Data Portal — Traffic Crashes (Crashes + People), Jan 2025 – Dec 2026.')
