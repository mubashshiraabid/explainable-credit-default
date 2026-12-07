from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import lightgbm
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix)

ROOT = Path(__file__).resolve().parent
SEED = 42
for folder in ['results', 'artifacts', 'data']:
    (ROOT / folder).mkdir(exist_ok=True)
path = ROOT / 'data' / 'credit_default_clean.csv'
if not path.exists():
    path = ROOT / 'credit_default_clean.csv'
df = pd.read_csv(path)
assert not df.isna().any().any(), 'Missing values detected.'
assert set(df.DEFAULT.unique()) == {0, 1}
assert df.ID.is_unique, 'Duplicate customer IDs detected.'
X = df.drop(columns=['ID', 'DEFAULT'])
y = df.DEFAULT.astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
for name, xx, yy in [('train', X_train, y_train), ('test', X_test, y_test)]:
    xx.assign(DEFAULT=yy).to_csv(ROOT / 'data' / f'{name}.csv', index=False)
cat = ['SEX', 'EDUCATION', 'MARRIAGE']
num = [c for c in X.columns if c not in cat]
def pipeline(model, scale=False):
    pre = ColumnTransformer([('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat), ('numerical', StandardScaler() if scale else 'passthrough', num)])
    return Pipeline([('preprocess', pre), ('model', model)])
models = {
    'Logistic Regression': (pipeline(LogisticRegression(max_iter=2000, random_state=SEED), True), {'model__C': [0.01, 0.1, 1, 10], 'model__class_weight': [None, 'balanced']}),
    'Random Forest': (pipeline(RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1)), {'model__max_depth': [8, 16, None], 'model__min_samples_leaf': [2, 10], 'model__class_weight': [None, 'balanced']}),
    'LightGBM': (pipeline(LGBMClassifier(random_state=SEED, verbosity=-1, n_jobs=1)), {'model__n_estimators': [100, 250], 'model__num_leaves': [15, 31], 'model__learning_rate': [0.03, 0.1], 'model__class_weight': [None, 'balanced']})}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
searches = {}
for name, (estimator, grid) in models.items():
    print(f'\nTuning {name}', flush=True)
    search = GridSearchCV(estimator, grid, scoring={'roc_auc':'roc_auc','pr_auc':'average_precision','balanced_accuracy':'balanced_accuracy'}, refit='roc_auc', cv=cv, n_jobs=2, verbose=1, error_score='raise')
    search.fit(X_train, y_train)
    searches[name] = search
    pd.DataFrame(search.cv_results_).to_csv(ROOT / 'results' / (name.lower().replace(' ', '_') + '_cv.csv'), index=False)
    print('Best CV ROC-AUC:', search.best_score_, 'Parameters:', search.best_params_, flush=True)
# Select black-box model using cross-validation only, before inspecting test metrics.
selected = max(['Random Forest', 'LightGBM'], key=lambda name: searches[name].best_score_)
rows = []
for name, search in searches.items():
    model = search.best_estimator_
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0,1]).ravel()
    rows.append({'model':name,'cv_roc_auc':search.best_score_, 'test_roc_auc':roc_auc_score(y_test, prob), 'test_average_precision':average_precision_score(y_test, prob), 'accuracy':accuracy_score(y_test,pred), 'balanced_accuracy':balanced_accuracy_score(y_test,pred), 'precision':precision_score(y_test,pred,zero_division=0), 'recall':recall_score(y_test,pred), 'f1':f1_score(y_test,pred), 'TN':tn,'FP':fp,'FN':fn,'TP':tp,'best_params':json.dumps(search.best_params_)})
    joblib.dump(model, ROOT / 'artifacts' / (name.lower().replace(' ', '_') + '.joblib'))
results = pd.DataFrame(rows)
results.to_csv(ROOT / 'results' / 'model_comparison.csv', index=False)
joblib.dump(searches[selected].best_estimator_, ROOT / 'artifacts' / 'selected_model.joblib')
X_train.sample(n=500, random_state=SEED).to_csv(ROOT / 'artifacts' / 'explanation_background.csv', index=False)
metadata = {'selected_model':selected,'selection_metric':'5-fold CV ROC-AUC','seed':SEED,'threshold':0.5,'features':list(X.columns),'sklearn_version':sklearn.__version__,'lightgbm_version':lightgbm.__version__,'train_n':len(X_train),'test_n':len(X_test)}
(ROOT / 'artifacts' / 'model_metadata.json').write_text(json.dumps(metadata, indent=2))
print('\n', results.drop(columns='best_params').to_string(index=False))
print('\nSelected black-box model:', selected)
