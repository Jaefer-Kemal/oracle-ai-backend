FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY *.py ./
COPY demo_data ./demo_data

# Run as an unprivileged user
RUN useradd --create-home appuser
USER appuser

# Render, Cloud Run and most hosts pass PORT
# SEED_DEMO_ON_START=true loads demo_data/ (skips files already loaded) before starting.
CMD ["sh", "-c", "if [ \"$SEED_DEMO_ON_START\" = true ]; then python seed_demo.py || echo 'Demo seed failed; starting anyway'; fi; exec uvicorn main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
