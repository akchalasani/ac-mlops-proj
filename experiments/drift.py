# A drift detector. We use two measures. The KS test asks, statistically, 
# whether two samples come from the same distribution, and gives a p value. 
import numpy as np
from scipy.stats import ks_2samp 
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

def psi(expected, actual, bins=10):
    edges= np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges) [0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
    
# The population stability index, PSI, measures how much the distribution moved. 
train = make_data(3000, seed=1)
same_week = make_data(1000, seed=2)
drifted = make_data(1000, seed=3, shifted=True)

# Below point one is stable, above point two five is a big shift.
for name, week in [("normal week", same_week), ("drifted week", drifted)]:
    print(name)
    
    # We compare the training data with a normal week, and with a drifted week, for three features. 
    # A feature is flagged, only if both measures agree. The normal week is fine. 
    # In the drifted week, charges and calls are flagged, with a huge index, exactly what we expected.
    for col in ["tenure", "charges", "calls"]:
        p = ks_2samp(train[col], week[col]).pvalue
        score = psi(train[col], week[col])
        flag = "DRIFT" if p < 0.01 and score > 0.1 else "ok"
        print(f" {col:8s} KS p={p:.4f} PSI={score:.2f} {flag}")