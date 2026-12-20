# Simple fairness check. 
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

train, test = make_data(4000, seed=1), make_data(2000, seed=2)
features = ["tenure", "charges", "calls", "contract"]

# We train a model, and score a test set.
model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0)
model.fit(train[features], train["churn"])

test["flagged"] = model.predict(test[features])
# Then we split customers into two groups, new customers, and long term customers. 
test["group"] = np.where(test["tenure"] < 12, "new customers", "long-term")

rates = {}
# For each group, we print two numbers. The share of customers the model flags as at risk, 
    # and the recall, meaning, of those who really leave, how many the model caught. 
for name, g in test.groupby("group"):
    rates[name] = g["flagged"].mean()
    recall = recall_score(g["churn"], g["flagged"])
    print(f"{name:14s} flagged {g['flagged'].mean():.2f} recall {recall:.2f}")
    
# Then we compare the flag rates, as a ratio. A common rule of thumb says the ratio should be above point eight. 
    # Here, the model catches far fewer of the long term customers who leave. 
    # That is a gap we must investigate, and either fix, or consciously accept, and document. 
ratio = min(rates.values()) / max(rates.values())
print("selection-rate ratio:", round(ratio, 2), "-->", "review needed" if ratio < 0.8 else "within the 0.8 rule")

'''
Common fairness measures:
There are several ways to define fair, and they can conflict. 
-Demographic parity asks that each group is selected at the same rate. 
-Equal opportunity asks that, among people who deserve a positive outcome, 
    each group is found at the same rate. 
-Predictive parity asks that a positive prediction is equally reliable for each group.

Measure	            Asks that	            Example
Demographic parity	same selection rate	    equal share flagged
Equal opportunity	same recall	            equal catch rate
Predictive parity	same precision	        flags equally reliable
'''

    

