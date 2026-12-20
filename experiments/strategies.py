import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

train = make_data(3000, seed=1)
X, y = train.drop(columns="churn"), train["churn"]
# old model - logisticRegression
old = LogisticRegression(max_iter=500).fit(X, y)
# new model - random forest
new = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0).fit(X, y)

# Live traffic arrives, two thousand customers.
live = make_data(2000, seed=5)
LX, ly = live.drop(columns="churn"), live["churn"]

# In shadow mode, both models predict, but only the old answers are used.
old_pred, new_pred = old.predict(LX), new.predict(LX)
# We print both scores, and compare them safely, with zero risk. 
print("\nshadow: old", round(accuracy_score(ly, old_pred), 3), 
      "| new, hidden from users", round(accuracy_score(ly, new_pred), 3))

# In a canary release, ten percent of requests are served by the new model. 
use_new = np.random.default_rng(0).random(len(LX)) < 0.10
served = np.where(use_new, new_pred, old_pred)
# we print the share, and the overall accuracy
print("\ncanary:", round(use_new.mean() * 100), "% on the new model, overall accuracy", round(accuracy_score(ly, served), 3))

# In an A/B test, we compare the two groups directly. 
# Notice that the new group looks a little better, but with so few customers, 
# that could be luck, so a real test needs enough data, and a statistical check.
print("\nA/B: old group", round(accuracy_score(ly[~use_new], old_pred[~use_new]), 3), "| new group", round(accuracy_score(ly[use_new], new_pred[use_new]), 3))