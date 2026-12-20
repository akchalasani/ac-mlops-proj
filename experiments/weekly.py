# Weekly quality report, simulated. 
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

train = make_data(3000, seed=1)
model = LogisticRegression(max_iter=500).fit(train.drop(columns="churn"), train["churn"])

print("week accuracy status")
for week in range(1, 9):
    # The world changes gradually, starting in week three. 
    mix = min(1.0, max(0.0, (week - 3) / 4))
    normal, shifted = make_data(800, seed=10 + week), make_data(800, seed=40 + week, shifted=True)
    batch = pd.concat([normal.sample(int(800 * (1 - mix)), random_state=week), 
                       shifted.sample(int(800 * mix), random_state=week)])
    # Each week, we score the model on that week's customers, and print the accuracy. 
        # if it falls below eighty percent, the report prints an alert.
    # For the first weeks, all is well.  
    # Then the accuracy slips, and from week five, the alert fires, every week. 
    # This is the moment to retrain, ideally on fresh data, which reflects the new world. 
    score = accuracy_score(batch["churn"], model.predict(batch.drop(columns="churn")))
    print(f"{week:>4} {score:.2f} {'ALERT: retrain' if score < 0.80 else 'ok'}")