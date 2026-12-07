from pathlib import Path
import json
import joblib
import cloudpickle
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(r'D:\ML\ML Project') if Path(r'D:\ML\ML Project').is_dir() else Path(__file__).resolve().parent
ART = ROOT / 'artifacts'
RESULTS = ROOT / 'results'
FIG = ROOT / 'figures'
SEED = 42

def build_explainers(model, background):
    features = list(background.columns)
    categorical = [features.index(c) for c in ['SEX','EDUCATION','MARRIAGE','PAY_1','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']]
    lime = LimeTabularExplainer(background.to_numpy(dtype=float), feature_names=features,
        categorical_features=categorical, class_names=['Non-default','Default'],
        mode='classification', discretize_continuous=True, random_state=SEED)
    tree = shap.TreeExplainer(model.named_steps['model'], feature_perturbation='tree_path_dependent', model_output='raw')
    return lime, tree

def explain(model, lime, tree, row, seed=42):
    features = list(row.index)
    pre = model.named_steps['preprocess']
    frame = row.to_frame().T.astype(float)
    prob = float(model.predict_proba(frame)[0,1])
    def predict(a):
        return model.predict_proba(pd.DataFrame(a, columns=features))
    # Reset the generator used by LIME and its surrogate for reproducibility.
    rng = np.random.RandomState(seed)
    lime.random_state = rng
    lime.base.random_state = rng
    if lime.discretizer is not None:
        lime.discretizer.random_state = rng
    le = lime.explain_instance(row.to_numpy(dtype=float), predict, labels=(1,), num_features=len(features), num_samples=5000)
    lw = np.zeros(len(features))
    for i, w in le.as_map()[1]:
        lw[i] = w
    z = pre.transform(frame)
    sv = tree.shap_values(z)
    if isinstance(sv, list):
        encoded = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        if sv.ndim != 3 or sv.shape[-1] != 2:
            raise ValueError(f'Unexpected SHAP output shape: {sv.shape}')
        encoded = sv[0,:,1]
    baseline = float(np.asarray(tree.expected_value).reshape(-1)[1])
    # Aggregate signed one-hot contributions back to original inputs.
    groups = []
    cat = ['SEX','EDUCATION','MARRIAGE']
    ohe = pre.named_transformers_['categorical']
    for c, levels in zip(cat, ohe.categories_):
        groups.extend([c]*len(levels))
    groups.extend([c for c in features if c not in cat])
    if len(groups) != len(encoded):
        raise ValueError('Encoded feature mapping mismatch')
    sw = pd.Series(encoded,index=groups).groupby(level=0).sum().reindex(features).to_numpy()
    reconstructed = baseline + sw.sum()
    error = abs(reconstructed-prob)
    if error > 1e-5:
        raise ValueError(f'SHAP output not on expected probability scale: {error}')
    lt = np.argsort(-np.abs(lw),kind='stable')[:3]
    st = np.argsort(-np.abs(sw),kind='stable')[:3]
    shared = sorted(set(lt)&set(st))
    comparable = [i for i in shared if abs(lw[i])>1e-12 and abs(sw[i])>1e-12]
    direction = np.mean([np.sign(lw[i])==np.sign(sw[i]) for i in comparable]) if comparable else np.nan
    metrics = dict(probability=prob,lime_prediction=float(np.asarray(le.local_pred).ravel()[0]),lime_fidelity=float(le.score),shap_baseline=baseline,shap_reconstructed=float(reconstructed),shap_error=float(error),top3_agreement=len(shared)/3,directional_agreement=float(direction),directional_n=len(comparable),lime_top3=';'.join(features[i] for i in lt),shap_top3=';'.join(features[i] for i in st))
    return metrics,pd.DataFrame({'feature':features,'LIME':lw,'SHAP':sw})

def plot_weights(weights, name):
    for method in ['LIME','SHAP']:
        w=weights.assign(magnitude=weights[method].abs()).nlargest(10,'magnitude').sort_values('magnitude')
        fig,ax=plt.subplots(figsize=(8,5))
        ax.barh(w.feature,w[method],color=['#b84c45' if v<0 else '#3976a8' for v in w[method]])
        ax.axvline(0,color='black',linewidth=.7)
        ax.set_title(f'{method}: {name} (default class)')
        ax.set_xlabel('Local surrogate coefficient' if method=='LIME' else 'Contribution to default probability')
        fig.tight_layout();fig.savefig(FIG/f'{name}_{method}.png',dpi=160);plt.close(fig)

def main():
    for folder in [RESULTS,FIG]: folder.mkdir(exist_ok=True)
    model=joblib.load(ART/'selected_model.joblib')
    background=pd.read_csv(ART/'explanation_background.csv')
    lime,tree=build_explainers(model,background)
    # LIME contains local lambda functions; cloudpickle supports them.
    with open(ART/'lime_explainer.pkl', 'wb') as f:
        cloudpickle.dump(lime, f)
    with open(ART/'lime_explainer.pkl', 'rb') as f:
        lime = cloudpickle.load(f)
    print('LIME explainer saved and reloaded successfully.', flush=True)
    joblib.dump(tree,ART/'shap_explainer.joblib')
    test=pd.read_csv(ROOT/'data'/'test.csv')
    sample=test.sample(n=50,random_state=SEED)
    records=[]; weights={}
    for j,(idx,row) in enumerate(sample.iterrows(),1):
        m,w=explain(model,lime,tree,row.drop('DEFAULT'))
        records.append(dict(test_row=int(idx),actual=int(row.DEFAULT),**m));weights[idx]=w
        print(f'{j}/50: row {idx}, fidelity={m["lime_fidelity"]:.3f}, agreement={m["top3_agreement"]:.3f}',flush=True)
    out=pd.DataFrame(records);out.to_csv(RESULTS/'explanation_evaluation.csv',index=False)
    cols=['lime_fidelity','shap_error','top3_agreement','directional_agreement']
    for n in [30,50]:
        out.iloc[:n][cols].agg(['count','mean','median','std','min','max']).to_csv(RESULTS/f'explanation_summary_{n}.csv')
    # Choose distinct illustrative cases from observed metrics, not fixed labels.
    high=out.sort_values(['top3_agreement','lime_fidelity'],ascending=False).iloc[0]
    low=out[out.test_row!=high.test_row].sort_values('lime_fidelity').iloc[0]
    disagree=out[~out.test_row.isin([high.test_row,low.test_row])].sort_values(['top3_agreement','lime_fidelity'],ascending=[True,False]).iloc[0]
    cases=[]
    for name,r in [('highest_agreement',high),('lowest_remaining_fidelity',low),('lowest_remaining_agreement',disagree)]:
        idx=int(r.test_row);cases.append(dict(case=name,**r.to_dict()));weights[idx].to_csv(RESULTS/f'{name}_weights.csv',index=False);plot_weights(weights[idx],name)
    pd.DataFrame(cases).to_csv(RESULTS/'representative_cases.csv',index=False)
    idx=int(high.test_row); stability=[]
    for seed in [42,100,200,300,400]:
        m,w=explain(model,lime,tree,test.loc[idx].drop('DEFAULT'),seed)
        stability.append(dict(seed=seed,test_row=idx,**m))
        w.to_csv(RESULTS/f'stability_weights_{seed}.csv',index=False)
    stab=pd.DataFrame(stability)
    reference=set(stab.iloc[0].lime_top3.split(';'))
    stab['agreement_with_seed_42']=stab.lime_top3.map(lambda s:len(reference & set(s.split(';')))/3)
    stab.to_csv(RESULTS/'lime_seed_stability.csv',index=False)
    print(out[cols].agg(['mean','median']).to_string())
    print('Completed explanation evaluation and saved artifacts.')

if __name__=='__main__': main()
