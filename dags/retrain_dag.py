# pipeline written for Airflow
from airflow.decorators import dag, task
from datetime import datetime

@dag(schedule="@weekly", start_date=datetime(2026, 1, 1), catchup=False)
def churn_retraining():
    
    @task
    def prepare_data():
        ...
        
    @task
    def train_model(data_path):
        ...
        
    @task
    def evaluate_and_register(model_path):
        ...
        
    evaluate_and_register(train_model(prepare_data()))
    
churn_retraining()