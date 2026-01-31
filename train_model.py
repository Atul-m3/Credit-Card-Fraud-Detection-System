import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

# Load dataset
df = pd.read_csv("AIML Dataset.csv")

# Drop leakage / useless columns if present
df = df.drop(columns=[c for c in ["isFlaggedFraud", "nameOrig", "nameDest"] if c in df.columns])

X = df.drop("isFraud", axis=1)
y = df["isFraud"]

categorical = ["type"]
numerical = [c for c in X.columns if c not in categorical]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical)
    ]
)

model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="aucpr",
    scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
    max_depth=6,
    learning_rate=0.05,
    n_estimators=300,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

pipeline.fit(X, y)

joblib.dump(pipeline, "model.pkl")

print("✅ Model trained and saved successfully")
