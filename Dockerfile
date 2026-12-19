FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src/app.py src/churn.py ./
COPY models/model.joblib models/
# The pipeline passes the git commit here, and /predict reports it as model_version.
ARG MODEL_VERSION=dev
ENV MODEL_VERSION=${MODEL_VERSION}
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
