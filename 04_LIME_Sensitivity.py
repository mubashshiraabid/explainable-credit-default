"""Additional experiment: fixed 30 held-out observations, no model retraining."""
from pathlib import Path
import importlib.util
import joblib
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ART, RESULTS, FIG = ROOT/'artifacts', ROOT/'results', ROOT/'figures'
SEED = 42


def main():
    RESULTS.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('original_experiment', ROOT/'03_Explainability_fixed.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    model = joblib.load(ART/'selected_model.joblib')
    tree = joblib.load(ART/'shap_explainer.joblib')
    background = pd.read_csv(ART/'explanation_background.csv')
    test = pd.read_csv(ROOT/'data'/'test.csv')
    previous = pd.read_csv(RESULTS/'explanation_evaluation.csv').iloc[:30].copy()
    ids = previous.test_row.astype(int).tolist()
    assert len(ids) == len(set(ids)) == 30
    assert ids == test.sample(n=50, random_state=SEED).index[:30].tolist(), 'Original test sample mismatch'
    features = list(background.columns)
    categorical = [features.index(c) for c in ['SEX','EDUCATION','MARRIAGE','PAY_1','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']]
    default = .75*np.sqrt(len(features))
    records, weights = [], []
    for factor in [.25,.5,1.,1.5,2.]:
        width = factor*default
        lime = LimeTabularExplainer(background.to_numpy(dtype=float), feature_names=features,
            categorical_features=categorical, class_names=['Non-default','Default'],
            mode='classification', discretize_continuous=True, random_state=SEED, kernel_width=width)
        for j, idx in enumerate(ids, 1):
            row = test.loc[idx].drop('DEFAULT').reindex(features)
            m,w = original.explain(model,lime,tree,row,seed=SEED)
            records.append(dict(test_row=idx, factor=factor, kernel_width=width,
                surrogate_error=abs(m['lime_prediction']-m['probability']), **m))
            weights.append(w.assign(test_row=idx,factor=factor,kernel_width=width))
            print(f'Width {width:.3f} | {j}/30 | row {idx} | R2={m["lime_fidelity"]:.4f}',flush=True)
    out = pd.DataFrame(records)
    out.to_csv(RESULTS/'lime_kernel_sensitivity.csv',index=False)
    pd.concat(weights,ignore_index=True).to_csv(RESULTS/'lime_kernel_weights.csv',index=False)
    metrics=['lime_fidelity','surrogate_error','top3_agreement','directional_agreement','shap_error']
    summary=out.groupby(['factor','kernel_width'])[metrics].agg(['count','mean','median','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary=summary.reset_index()
    summary.to_csv(RESULTS/'lime_kernel_summary.csv',index=False)
    base=out[out.factor==1].set_index('test_row')
    check=base.lime_fidelity-previous.set_index('test_row').lime_fidelity
    print('Maximum original vs default fidelity difference:',check.abs().max())
    if check.abs().max()>1e-6:
        print('WARNING: default does not reproduce original scores; investigate before interpreting.')
    paired=out.join(base[['lime_fidelity','lime_top3']].rename(columns={'lime_fidelity':'default_fidelity','lime_top3':'default_top3'}),on='test_row')
    paired['fidelity_change']=paired.lime_fidelity-paired.default_fidelity
    paired['top3_overlap_with_default']=[len(set(a.split(';')) & set(b.split(';')))/3 for a,b in zip(paired.lime_top3,paired.default_top3)]
    paired.to_csv(RESULTS/'lime_kernel_paired.csv',index=False)
    for metric,label in [('lime_fidelity','Weighted local R²'),('surrogate_error','Absolute surrogate probability error'),('top3_agreement','Top-3 agreement with SHAP')]:
        fig,ax=plt.subplots(figsize=(7,4))
        groups=[out.loc[out.factor==f,metric].dropna().values for f in summary.factor]
        ax.boxplot(groups, tick_labels=[f'{v:.2f}' for v in summary.kernel_width],showmeans=True)
        ax.set_xlabel('LIME kernel width'); ax.set_ylabel(label); ax.set_title(label+' across 30 test observations')
        fig.tight_layout(); fig.savefig(FIG/f'kernel_{metric}.png',dpi=160); plt.close(fig)
    # Re-select distinct cases strictly inside the primary evaluation sample.
    high=base.sort_values(['top3_agreement','lime_fidelity'],ascending=False).iloc[0]
    low=base.drop(high.name).sort_values('lime_fidelity').iloc[0]
    disagree=base.drop([high.name,low.name]).sort_values(['top3_agreement','lime_fidelity'],ascending=[True,False]).iloc[0]
    cases=[]
    all_weights=pd.concat(weights,ignore_index=True)
    for name,r in [('high_fidelity',high),('low_fidelity',low),('lowest_agreement',disagree)]:
        cases.append(dict(case=name,test_row=r.name,**r.to_dict()))
        w=all_weights[(all_weights.factor==1)&(all_weights.test_row==r.name)][['feature','LIME','SHAP']]
        w.to_csv(RESULTS/f'primary30_{name}_weights.csv',index=False)
        original.FIG=FIG
        original.plot_weights(w,f'primary30_{name}')
    pd.DataFrame(cases).to_csv(RESULTS/'primary30_cases.csv',index=False)
    print(summary.to_string(index=False))
    print('Completed. Existing model, explainers, and original results were not overwritten.')

if __name__=='__main__':
    main()
