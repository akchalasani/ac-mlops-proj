import mlflow
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestClassifier
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

mlflow.set_tracking_uri("sqlite:///mlflow.db")
df = make_data(2000, seed=1)
X, y = df.drop(columns="churn"), df["churn"]

for depth in (3, 8):
    with mlflow.start_run():
        model = RandomForestClassifier(max_depth=depth, random_state=0).fit(X, y)
        info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
        mlflow.register_model(info.model_uri, "churn-model")
        
client = MlflowClient()
for v in client.search_model_versions("name='churn-model'"):
    print("version", v.version, "created")
    
client.set_registered_model_alias("churn-model", "champion", 2)
champion = mlflow.pyfunc.load_model("models:/churn-model@champion")
print("champion is version", client.get_model_version_by_alias("churn-model", "champion").version)
print("prediction:", champion.predict(X.head(3)).tolist())