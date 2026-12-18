def test_no_missing_values(data):
    assert not data.isna().any().any()
    
def test_charges_are_positive(data):
    assert (data["charges"] > 0).all()
    
def test_churn_rate_is_plausible(data):
    assert 0.1 < data["churn"].mean() < 0.6