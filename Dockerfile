FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    LLM_PROVIDER=ollama \
    OLLAMA_MODEL=llama3.2 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

WORKDIR /app

# Systempakete für Graphviz und Builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    graphviz \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
