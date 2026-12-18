import sys
import mlflow
import json, joblib, yaml, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from churn import make_data

# We name an experiment and prepare the data
mlflow.set_experiment("churn")
df = make_data(3000, seed=1)
X, y = df.drop(columns="churn"), df["churn"]
split = 2200
Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

# helper function
def run(name, model, params):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        mlflow.log_metric("accuracy", accuracy_score(yte, pred))
        mlflow.log_metric("f1", f1_score(yte, pred))
        print(name, "accuracy", round(accuracy_score(yte, pred), 3))

# simple model        
run("logreg", LogisticRegression(max_iter=500), {"model": "logreg", "C": 1.0})
# small forest
run("forest-small", RandomForestClassifier(n_estimators=20, max_depth=3,
    random_state=0), {"model": "forest", "n_estimators": 20, "max_depth": 3})
# big forest
run("forest-big", RandomForestClassifier(n_estimators=200, max_depth=8, 
    random_state=0), {"model": "forest", "n_estimators": 200, "max_depth": 8})

params = yaml.safe_load(open("params.yaml"))["train"]
df = pd.read_csv("data/churn.csv")
X, y = df.drop(columns="churn"), df["churn"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)

#model = RandomForestClassifier(**params, random_state=0).fit(Xtr, ytr)
model = RandomForestClassifier(**params, class_weight="balanced", 
                               random_state=0).fit(Xtr, ytr)
pred = model.predict(Xte)
accuracy = accuracy_score(yte, pred)
joblib.dump(model, "models/model.joblib")
json.dump({"accuracy": round(accuracy, 3), "f1": round(f1_score(yte, pred), 3)},
          open("metrics.json", "w"))
print("accuracy", round(accuracy, 3))