import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.linear_model import LogisticRegression
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

# Here is a model exported to ONNX

# We train a simple model as usual
df = make_data(2000, seed=1)
X, y = df.drop(columns="churn").astype(np.float32), df["churn"]
model = LogisticRegression(max_iter=500).fit(X, y)

# Then one call converts it to the ONNX format, and we save the file.
onnx_model = to_onnx(model, X.to_numpy()[:1], options={"zipmap": False})
with open("churn.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

# Now a completely different engine, ONNX Runtime, loads that file.    
session = ort.InferenceSession("churn.onnx")
name = session.get_inputs()[0].name
# We feed it five customers, and print its answers.
labels, probs = session.run(None, {name: X.to_numpy()[:5]})
print("onnx     :", labels.tolist())
# Next to them, the original answers from scikit learn. 
print("sklearn :", model.predict(X.head(5)).tolist())
# They match exactly.
print("same answers:", bool((labels == model.predict(X.head(5))).all()))