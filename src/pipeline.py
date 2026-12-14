import joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from churn import make_data

df = make_data(2000, seed=1)
X, y = df.drop(columns="churn"), df["churn"]

# The column transformers prepares the inputs.
prep = ColumnTransformer([
    ("numbers", StandardScaler(), ["tenure", "charges", "calls"]),
    ("contract", OneHotEncoder(), ["contract"]), 
])
pipe = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=500))])
pipe.fit(X, y)
joblib.dump(pipe, "model.joblib")

loaded = joblib.load("model.joblib")
new_customer = pd.DataFrame([{"tenure": 3, "charges": 95.0, "calls": 4, "contract": 0}])

print("churn probability:", round(loaded.predict_proba(new_customer) [0][1], 2))