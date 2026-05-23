import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from category_encoders import TargetEncoder
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')



dataset = pd.read_csv('base.csv')
print(f"Loaded {len(dataset):,} rows × {dataset.shape[1]} columns")
print(dataset.dtypes, "\n")


# Binary
dataset['gender'] = dataset['gender'].map({'male': 0, 'female': 1})

# Ordinal physical order matters
body_order = {'Skinny': 0, 'Average': 1, 'Athletic': 2, 'Muscular': 3, 'Overweight': 4}
dataset['body_type'] = dataset['body_type'].map(body_order)


# High-cardinality categoricals 
HIGH_CARD = ['profession', 'health_condition', 'inventory', 'skill']

# Target
X = dataset.drop(columns='survived')
y = dataset['survived'].astype(int)

print("Feature matrix:", X.shape)
print("Class balance:\n", y.value_counts(), "\n")



# TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y          # keeps 50/50 balance in both splits
)


# on professions / items that appear only a few times

encoder = TargetEncoder(cols=HIGH_CARD, smoothing=10)

model = xgb.XGBClassifier(
    n_estimators      = 500,
    max_depth         = 6,
    learning_rate     = 0.05,
    subsample         = 0.8,        # row sampling per tree
    colsample_bytree  = 0.8,        # feature sampling per tree
    min_child_weight  = 5,          # min samples in leaf — reduces overfitting
    gamma             = 0.1,        # min loss reduction to split
    reg_alpha         = 0.1,        # L1 regularisation
    reg_lambda        = 1.0,        # L2 regularisation
    eval_metric       = 'logloss',
    early_stopping_rounds = 30,     # stops if no improvement for 30 rounds
    random_state      = 42,
    n_jobs            = -1,
    verbosity         = 0,
)

pipeline = Pipeline([
    ('encoder', encoder),
    ('model',   model),
])


# ─────────────────────────────────────────────
# 5. FIT  with early stopping
# ─────────────────────────────────────────────
# XGBoost early stopping needs eval_set — encode the test set first
X_train_enc = encoder.fit_transform(X_train, y_train)
X_test_enc  = encoder.transform(X_test)

model.fit(
    X_train_enc, y_train,
    eval_set=[(X_test_enc, y_test)],
    verbose=False,
)

best_round = model.best_iteration
print(f"Best boosting round: {best_round}")


# ─────────────────────────────────────────────
# 6. EVALUATE
# ─────────────────────────────────────────────
y_pred = model.predict(X_test_enc)
y_pred_prob = model.predict_proba(X_test_enc)[:, 1]

acc = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print("\n── Test Results ───────────────────────")
print(f"Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
print(f"ROC-AUC  : {roc_auc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Not survived', 'Survived']))

#cros val
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Re-encode full X for CV (pipeline handles per-fold fitting)
cv_scores = cross_val_score(
    Pipeline([('encoder', TargetEncoder(cols=HIGH_CARD, smoothing=10)),
              ('model', xgb.XGBClassifier(
                  n_estimators=best_round or 300,
                  max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, gamma=0.1,
                  reg_alpha=0.1, reg_lambda=1.0,
                  random_state=42, n_jobs=-1, verbosity=0,
              ))]),
    X, y, cv=cv, scoring='roc_auc', n_jobs=-1
)

print(f"\n── 5-Fold CV ROC-AUC ──────────────────")
print(f"Folds  : {np.round(cv_scores, 4)}")
print(f"Mean   : {cv_scores.mean():.4f}")
print(f"Std    : {cv_scores.std():.4f}")


# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
feature_names = X_train_enc.columns.tolist()
importances   = model.feature_importances_
feat_df = (
    pd.DataFrame({'feature': feature_names, 'importance': importances})
    .sort_values('importance', ascending=False)
)

print("\n── Feature Importances ────────────────")
print(feat_df.to_string(index=False))
# ─────────────────────────────────────────────
# 10. PREDICT ON NEW ROW  (example)
# ─────────────────────────────────────────────
new_person = pd.DataFrame([{
    'gender'          : 0,                 # male
    'age'             : 28.0,
    'body_type'       : 2,                 # Athletic
    'height_m'        : 1.80,
    'profession'      : 'Combat Medic',
    'experience_years': np.log1p(5),
    'health_condition': 'Healthy',
    'inventory'       : 'Trauma Kit',
    'skill'           : 'First Aid',
}])

new_enc  = encoder.transform(new_person)
prob     = model.predict_proba(new_enc)[0][1]
pred     = model.predict(new_enc)[0]
print(f"\nNew person survival probability : {prob:.2%}")
print(f"Prediction                       : {'Survived' if pred == 1 else 'Not survived'}")
joblib.dump(model, 'model.pkl')
joblib.dump(encoder, 'encoder.pkl')