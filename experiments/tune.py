import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

optuna.logging.set_verbosity(optuna.logging.WARNING)
df = make_data(2000, seed=1)
X, y = df.drop(columns="churn"), df["churn"]

def objective(trial):
    model = RandomForestClassifier(
        n_estimators=trial.suggest_int("n_estimators", 20, 200), 
        max_depth=trial.suggest_int("max_depth", 2, 12), 
        min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20), 
        random_state=0, 
    )
    return cross_val_score(model, X, y, cv=3).mean()

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=20)
print("trials run:", len(study.trials))
print("best score", round(study.best_value, 3))
print("best params:", study.best_params)