# Global method, permutation importance. it is beautifully simple. Shuffle one feature,
    # breaking its link to the answer, and measure how much the model's score drops.
    # if the score collapses, the feature mattered. If nothing changes, it did not. 
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

# We train a model, run the method then times for stability, and sort the features by their importance. 
train, test = make_data(4000, seed=1), make_data(1500, seed=2)
features = ["tenure", "charges", "calls", "contract"]
model = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=0)
model.fit(train[features], train["churn"])

result = permutation_importance(model, test[features], test["churn"], n_repeats=10, random_state=0)
ranked = sorted(zip(features, result.importances_mean), key=lambda p: -p[1])
# Then we print a small bar of each. Tenure, support calls, and charges matter most, and contract matter least. 
    # This matches what we know about the data, which is reassuring. 
for name, score in ranked:
    print(f"{name:9s} {'#' * int(score * 1000):30s} {score:.3f}")

'''
Other explanation tools:
There are more tools. 

SHAP: assigns each feature a share of the credit, for each single prediction, 
and is the most popular choice for local explanations. 

LIME: fits a simple model around one prediction. 

Partial dependence plots: show how the average prediction changes as one feature moves. 

And, for simple models:, like linear models and small trees, the model itself is the explanation. 
If you need to explain decisions, consider choosing a simpler model, even at a small cost in accuracy.
'''
