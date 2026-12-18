import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from churn import make_data

# The first compares our model with a baseline, that always predicts the most common answer. 
    # We use the F one score, because only about one customer in eight leaves, 
    # so a lazy model that says nobody leaves, already scores high accuracy. 
def test_beats_the_baseline(model):
    test = make_data(1000, seed=2)
    X, y = test.drop(columns="churn"), test["churn"]
    baseline = DummyClassifier(strategy="most_frequent").fit(X, y)
    assert f1_score(y, model.predict(X)) > f1_score(y, baseline.predict(X)) + 0.2
    
# The second test is a behaviour test.
    # Two identical customers, except that one called support six times. 
    # The riskier one must receive a higher churn probability. 
def test_more_support_calls_never_lowers_risk(model):
    low = pd.DataFrame([{"tenure": 24, "charges": 70.0, "calls": 0, "contract": 0}])
    high = pd.DataFrame([{"tenure": 24, "charges": 70.0, "calls": 6, "contract": 0}])
    assert model.predict_proba(high)[0][1] > model.predict_proba(low)[0][1]
    
# The third checks that outputs are valid probabilities.
def test_prediction_is_a_probability(model):
    p = model.predict_proba(pd.DataFrame([{"tenure": 12, "charges": 50.0, "calls": 2, "contract": 1}]))[0][1]
    assert 0.0 < p < 1.0
    
