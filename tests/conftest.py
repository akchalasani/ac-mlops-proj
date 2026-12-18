import os
import pytest
from sklearn.linear_model import LogisticRegression
from churn import make_data


@pytest.fixture(scope="session")
def data():
    df = make_data(3000, seed=1)
    if os.environ.get("INJECT_BAD_DATA"):
        df.loc[0, "charges"] = -5.0
    return df 

@pytest.fixture(scope="session")
def model(data):
    X, y= data.drop(columns="churn"), data["churn"]
    return LogisticRegression(max_iter=500).fit(X, y)
