import json

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

with open('params.yaml') as f:
    params = yaml.safe_load(f)['train']

df = pd.read_csv('data/raw/credit_default.csv')

# SEX is excluded from the model. It stays in the CSV for fairness checks later.
FEATURES = [c for c in df.columns if c not in ('default', 'SEX')]

X = df[FEATURES]
y = df['default']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params['test_size'],
    stratify=y,
    random_state=params['random_state'],
)

model = RandomForestClassifier(
    n_estimators=params['n_estimators'],
    max_depth=params['max_depth'],
    class_weight='balanced',
    n_jobs=-1,
    random_state=params['random_state'],
)
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
metrics = {
    'roc_auc': round(roc_auc_score(y_test, proba), 4),
    'pr_auc': round(average_precision_score(y_test, proba), 4),
}
print(metrics)
print(classification_report(y_test, model.predict(X_test)))

joblib.dump(model, 'model.joblib')
with open('metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)
print('Saved model.joblib and metrics.json')
