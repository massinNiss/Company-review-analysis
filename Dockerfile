FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

RUN useradd -m -u 1000 user

WORKDIR /app

COPY --chown=user:user requirements-prod.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-prod.txt

COPY --chown=user:user app.py .
COPY --chown=user:user src/ ./src/
COPY --chown=user:user models/ ./models/
COPY --chown=user:user templates/ ./templates/
COPY --chown=user:user static/ ./static/
COPY --chown=user:user notebooks/ ./notebooks/
COPY --chown=user:user data/sample_reviews.csv ./data/sample_reviews.csv
COPY --chown=user:user data/test_manual.csv ./data/test_manual.csv
COPY --chown=user:user README.md ./

USER user

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
