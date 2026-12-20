 # The service layer is easy to measure, with Prometheus. 
import random
from prometheus_client import Counter, Histogram, generate_latest, CollectorRegistry
 
registry = CollectorRegistry()
 # Here we create two instruments. 
    # A counter, which only goes up, counts predictions, labelled by outcome. 
    # A histogram records how long each prediction took, in buckets.
requests = Counter("predictions_total", "Predictions served", ["outcome"], registry=registry)
latency = Histogram("prediction_seconds", "Time to predict", buckets=(0.01, 0.05, 0.1, 0.5), registry=registry)

random.seed(0)
# We simulate two hundred requests, and then print the metrics, in the text format that Prometheus reads. 
for _ in range(200):
    seconds = random.expovariate(1 / 0.03)
    latency.observe(seconds)
    requests.labels("churn" if random.random() < 0.15 else "stay").inc()
    
# We see how many predictions said churn, and how many said stay. 
    # and the histogram shows that most requests finished within fifty milliseconds, 
    # almost all within a tenth of a second.
for line in generate_latest(registry).decode().splitlines():
    if line.startswith(("predictions_total", "prediction_seconds_bucket", "prediction_seconds_count")):
      print(line)  