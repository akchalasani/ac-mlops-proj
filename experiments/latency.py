import time 
import numpy as np
from sklearn.linear_model import LogisticRegression
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

df = make_data(3000, seed=1)
model = LogisticRegression(max_iter=500).fit(df.drop(columns='churn'), df['churn'])
row = df.drop(columns='churn').head(1)

times = []
for _ in range(200):
    start = time.perf_counter()
    model.predict_proba(row)
    times.append((time.perf_counter() - start) * 1000)
    
print('median ms:', round(float(np.percentile(times, 50)), 2))
print('p99 ms   :', round(float(np.percentile(times, 99)), 2))