FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY evalkit ./evalkit
COPY datasets ./datasets
COPY gates.yml simulate_traffic.py ./
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "evalkit.api:app", "--host", "0.0.0.0", "--port", "8000"]
