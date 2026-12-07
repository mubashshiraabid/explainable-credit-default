from pathlib import Path
import json
import threading
import joblib
import cloudpickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from explanation_utils import explain

ROOT = Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
st.set_page_config(page_title='Explainable Credit Default Prediction', layout='wide')
st.title('Explainable Credit Default Prediction')
st.caption('Random Forest | LIME and SHAP | Educational prototype')

@st.cache_resource
def load_artifacts():
    model = joblib.load(ART / 'selected_model.joblib')
    with (ART / 'lime_explainer.pkl').open('rb') as f:
        lime = cloudpickle.load(f)
    tree = joblib.load(ART / 'shap_explainer.joblib')
    metadata = json.loads((ART / 'model_metadata.json').read_text())
    return model, lime, tree, metadata, threading.Lock()

try:
    model, lime, tree, meta, lock = load_artifacts()
except Exception as exc:
    st.error(f'Unable to load saved artifacts: {exc}')
    st.stop()

features = meta['features']
st.write('Enter historical financial information for one customer. Monetary amounts are in New Taiwan dollars (NT$).')
with st.form('customer'):
    a,b,c = st.columns(3)
    values = {}
    with a:
        values['LIMIT_BAL'] = st.number_input('Credit limit', min_value=1, value=140000, step=1000)
        values['AGE'] = st.number_input('Age', min_value=18, max_value=100, value=35)
    with b:
        values['SEX'] = st.selectbox('Sex (dataset coding)', [1,2], format_func=lambda v:{1:'Male',2:'Female'}[v])
        values['EDUCATION'] = st.selectbox('Education', [1,2,3,4], index=1, format_func=lambda v:{1:'Graduate school',2:'University',3:'High school',4:'Other'}[v])
    with c:
        values['MARRIAGE'] = st.selectbox('Marital status', [1,2,3], index=1, format_func=lambda v:{1:'Married',2:'Single',3:'Other'}[v])
    st.subheader('Six-month financial history')
    st.caption('Repayment codes: -2, -1 and 0 are historical non-delay codes; positive values represent recorded months of delay. Month 1 is September 2005, month 6 is April 2005.')
    cols = st.columns(3)
    for i in range(1,7):
        with cols[(i-1)%3]:
            st.markdown(f'**Month {i}**')
            values[f'PAY_{i}'] = st.selectbox(f'Repayment status {i}', list(range(-2,9)), index=2)
            values[f'BILL_AMT{i}'] = st.number_input(f'Bill amount {i}', value=20000, step=1000)
            values[f'PAY_AMT{i}'] = st.number_input(f'Payment amount {i}', min_value=0, value=2000, step=500)
    submit = st.form_submit_button('Predict and explain')

if submit:
    row = pd.Series(values).reindex(features).astype(float)
    if row.isna().any() or not np.isfinite(row).all():
        st.error('All inputs must be valid finite numbers.')
        st.stop()
    try:
        with st.spinner('Calculating prediction and explanations...'):
            with lock:
                m,w = explain(model,lime,tree,row,seed=42)
    except Exception as exc:
        st.error(f'Explanation failed: {exc}')
        st.stop()
    p=m['probability']; threshold=meta.get('threshold',0.5)
    st.subheader('Prediction')
    a,b,c=st.columns(3)
    a.metric('Default probability',f'{p:.2%}'); b.metric('Non-default probability',f'{1-p:.2%}')
    c.metric('Predicted class','Default' if p>=threshold else 'Non-default')
    st.caption(f'Classification threshold: {threshold:.2f}')
    a,b=st.columns(2)
    for col,method in [(a,'LIME'),(b,'SHAP')]:
        with col:
            st.subheader(method)
            top=w.assign(magnitude=w[method].abs()).nlargest(10,'magnitude').sort_values('magnitude')
            fig,ax=plt.subplots(figsize=(7,4))
            ax.barh(top.feature,top[method],color=['#bb5544' if v<0 else '#3976a8' for v in top[method]])
            ax.axvline(0,color='gray',linewidth=1)
            ax.set_xlabel('Local surrogate coefficient' if method=='LIME' else 'Contribution to default probability')
            fig.tight_layout();st.pyplot(fig);plt.close(fig)
    st.subheader('Explanation diagnostics')
    st.table(pd.DataFrame({'Diagnostic':['LIME weighted fidelity (R²)','Black-box probability','LIME surrogate prediction','SHAP baseline probability','SHAP reconstructed probability','SHAP absolute reconstruction error','Top-3 agreement','Directional agreement','Comparable shared features'], 'Value':[f"{m['lime_fidelity']:.4f}",f'{p:.6f}',f"{m['lime_prediction']:.6f}",f"{m['shap_baseline']:.6f}",f"{m['shap_reconstructed']:.6f}",f"{m['shap_error']:.3e}",f"{m['top3_agreement']:.2%}",f"{m['directional_agreement']:.2%}" if np.isfinite(m['directional_agreement']) else 'Not applicable',str(m['directional_n'])]}))
    st.caption('Both explanations target the default-class probability. LIME coefficients describe the local surrogate and have a different reference point from SHAP contributions.')
    st.write('LIME top three:',m['lime_top3'].replace(';',', '));st.write('SHAP top three:',m['shap_top3'].replace(';',', '))
    st.subheader('Plain-language interpretation')
    for _,r in w.assign(magnitude=w.SHAP.abs()).nlargest(3,'magnitude').iterrows():
        direction='increased' if r.SHAP>0 else 'decreased' if r.SHAP<0 else 'did not change'
        st.write(f"{r.feature} ({row[r.feature]:g}) {direction} the explained default probability relative to the baseline by {abs(r.SHAP)*100:.2f} percentage points.")
    if m['lime_fidelity']<0.5:
        st.warning('LIME has low local fidelity for this observation (below 0.5, an illustrative diagnostic threshold). Interpret its explanation cautiously.')
    st.info('These explanations describe model behaviour, not causal effects. The model uses historical Taiwanese data and includes demographic variables. It is not validated for real lending decisions.')
    st.download_button('Download feature contributions',w.to_csv(index=False),'feature_contributions.csv','text/csv')
