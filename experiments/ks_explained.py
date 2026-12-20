# A closer look at the KS test: what it measures, and where it surprises you.
# Companion to drift.py: shows why drift.py flags a feature only when KS and PSI agree.
import warnings
import numpy as np
from scipy.stats import ks_2samp
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))  # so `import churn` finds src/churn.py
from churn import make_data

# With many tied values (part 5) scipy can't compute the exact p value and says so; that's expected here.
warnings.filterwarnings("ignore", message="ks_2samp: Exact calculation unsuccessful")

rng = np.random.default_rng(0)
train = make_data(3000, seed=1)

# 1. What the statistic is: the biggest vertical gap between the two cumulative curves.
#    For every value x, compare "share of train <= x" with "share of live <= x".
live = make_data(1000, seed=3, shifted=True)
a, b = np.sort(train["charges"].to_numpy()), np.sort(live["charges"].to_numpy())
grid = np.concatenate([a, b])
gaps = np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b))
worst = grid[gaps.argmax()]
res = ks_2samp(a, b)
print("1. KS statistic = largest gap between the two cumulative curves")
print(f"   by hand D={gaps.max():.3f} at charges={worst:.2f} | scipy D={res.statistic:.3f}, p={res.pvalue:.2g}")
print(f"   {np.mean(a <= worst):.0%} of training customers pay <= {worst:.2f}, but only {np.mean(b <= worst):.0%} of live ones\n")

# 2. Same tiny shift, different sample sizes: p depends heavily on n, the effect does not.
print("2. A tiny +1.5 shift in charges, at growing sample sizes")
for n in [200, 2000, 20000, 200000]:
    x = rng.normal(65, 18, n)
    y = rng.normal(66.5, 18, n)
    r = ks_2samp(x, y)
    print(f"   n={n:>6}  D={r.statistic:.3f}  p={r.pvalue:.2g}  {'flagged' if r.pvalue < 0.01 else 'not flagged'}")
print("   D settles near the true gap (~0.033; small samples are noisy), while p keeps falling.\n"
      "   With big traffic, KS flags harmless shifts.\n")

# 3. Same average, different spread: a mean comparison misses it, KS catches it.
x = rng.normal(65, 18, 2000)
y = rng.normal(65, 30, 2000)
r = ks_2samp(x, y)
print("3. Same mean, wider spread")
print(f"   means {x.mean():.1f} vs {y.mean():.1f}  ->  KS D={r.statistic:.3f}, p={r.pvalue:.2g}\n")

# 4. No drift at all, 1000 times: how often does p < 0.01 happen by chance?
false = sum(ks_2samp(rng.normal(65, 18, 1000), rng.normal(65, 18, 1000)).pvalue < 0.01 for _ in range(1000))
print("4. 1000 weeks with no drift")
print(f"   flagged {false} times ({false / 10:.1f}%), close to the 1% the threshold allows")
print(f"   checking 3 features each week -> about {1 - 0.99**3:.1%} of normal weeks raise some alarm\n")

# 5. Discrete features (calls is a whole-number count): many ties make KS conservative.
same = [ks_2samp(make_data(1000, seed=s)["calls"], make_data(1000, seed=s + 500)["calls"]).pvalue for s in range(200)]
print("5. calls is a count with many ties; 200 normal-vs-normal comparisons")
print(f"   p < 0.01 in {np.mean(np.array(same) < 0.01):.1%} of them (continuous data would give ~1%)")
