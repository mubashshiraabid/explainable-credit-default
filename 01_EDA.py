from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA = BASE / 'data'
RESULTS = BASE / 'results'
FIGURES = BASE / 'figures'
for folder in (DATA, RESULTS, FIGURES):
    folder.mkdir(exist_ok=True)
source = Path(r"D:\ML\ML Project\default of credit card clients.xls")
if not source.is_file():
    raise FileNotFoundError(f"Dataset not found: {source}")
df = pd.read_excel(source, header=1, engine='xlrd')
df.columns = df.columns.astype(str).str.strip()
df = df.rename(columns={'default payment next month': 'DEFAULT', 'PAY_0': 'PAY_1'})
assert 'DEFAULT' in df and 'ID' in df
print('Original shape:', df.shape)
print('Missing values by column:\n', df.isna().sum())
print('Missing values:', df.isna().sum().sum())
print('Duplicate IDs:', df['ID'].duplicated().sum())
print('Exact duplicate rows:', df.duplicated().sum())
print('Repeated predictor profiles:', df.drop(columns=['ID','DEFAULT']).duplicated().sum())
assert not df['ID'].duplicated().any(), 'Investigate repeated IDs before proceeding.'
assert set(df['DEFAULT'].unique()) == {0, 1}
for c in ['SEX','EDUCATION','MARRIAGE','PAY_1','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:
    print('\n', c, df[c].value_counts(dropna=False).sort_index().to_string())
# Consolidate undocumented education and marital codes into Other.
df['EDUCATION'] = df['EDUCATION'].replace({0:4,5:4,6:4})
df['MARRIAGE'] = df['MARRIAGE'].replace({0:3})
# Preserve observed repayment codes and legitimate negative bill amounts.
# Keep customer ID for traceability; exclude it from all model features later.
df.to_csv(DATA / 'credit_default_clean.csv', index=False)
summary = df.describe(include='all').T
summary.to_csv(RESULTS / 'descriptive_statistics.csv')
print('\nTarget counts:\n', df['DEFAULT'].value_counts())
print('\nTarget proportions:\n', df['DEFAULT'].value_counts(normalize=True))
sns.set_theme(style='whitegrid')
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(data=df,x='DEFAULT',ax=ax)
ax.set_xticks([0,1], ['Non-default','Default'])
ax.set_title('Target distribution')
fig.tight_layout(); fig.savefig(FIGURES/'target_distribution.png',dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(7,4))
sns.histplot(data=df,x='LIMIT_BAL',hue='DEFAULT',bins=35,element='step',ax=ax)
ax.set_title('Credit limits by default status')
fig.tight_layout(); fig.savefig(FIGURES/'credit_limit.png',dpi=160); plt.close(fig)
fig, ax = plt.subplots(figsize=(13,11))
sns.heatmap(df.drop(columns='ID').corr(numeric_only=True),cmap='coolwarm',center=0,ax=ax)
ax.set_title('Exploratory Pearson correlations')
fig.tight_layout(); fig.savefig(FIGURES/'correlation.png',dpi=160); plt.close(fig)
print('\nEDA completed. Files saved in data/, results/, figures/.')
