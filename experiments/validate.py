import pandas as pd
import pandera.pandas as pa
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

schema = pa.DataFrameSchema({
    "tenure": pa.Column(int, pa.Check.in_range(0, 100)), 
    "charges": pa.Column(float, pa.Check.gt(0)), 
    "calls": pa.Column(int, pa.Check.ge(0)), 
    "contract": pa.Column(int, pa.Check.isin([0, 1, 2])), 
    "churn": pa.Column(int, pa.Check.isin([0, 1])),
})

good = make_data(500, seed=1)
schema.validate(good)
print("good data: passed")

# damage the data on purpose
bad = good.copy()
bad.loc[0, "charges"] = -5.0
bad.loc[1, "contract"] = 7
try:
    schema.validate(bad, lazy=True)
except pa.errors.SchemaErrors as err:
    print("bad data: failed")
    print(err.failure_cases[["column", "check", "failure_case"]].to_string(
        index=False))