from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

df = make_data(1500, seed=1)
X, y = df.drop(columns="churn"), df["churn"]

def score(split_seed, model_seed):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
        random_state=split_seed)
    model = RandomForestClassifier(n_estimators=30, max_depth=6, 
        random_state=model_seed)
    model.fit(Xtr, ytr)
    return round(accuracy_score(yte, model.predict(Xte)), 3)
    
print("no seed:", [score(None, None) for _ in range(3)])
print("seeded :", [score(42, 42) for _ in range(3)])