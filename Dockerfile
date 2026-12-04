# Full containerisation: reproduces the exact environment for the Streamlit app.
#   docker build -t crash-injury .
#   docker run -p 8501:8501 crash-injury      ->  http://localhost:8501
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# libgomp is needed by XGBoost and scikit-learn for multithreading
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py app_utils.py ./
COPY pages ./pages
COPY .streamlit ./.streamlit
COPY data/processed ./data/processed
COPY models ./models

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
