from churn import make_data

make_data(3000, seed=1).to_csv("data/churn.csv", index=False)
print("prepared 3000 rows")