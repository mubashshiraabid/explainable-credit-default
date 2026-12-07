import numpy as np
import pandas as pd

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

