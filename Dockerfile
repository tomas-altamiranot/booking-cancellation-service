# Serves the API only. Training stays outside the image: it needs the 16 MB
# dataset and minutes of CPU, neither of which belongs in something that has
# to start fast and often.
FROM python:3.13-slim

# Dependencies are their own layer, so editing application code does not
# reinstall scikit-learn and LightGBM on every build.
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/

# The fitted model is mounted, not baked in:
#   docker run -p 8000:8000 -v "$PWD/models:/app/models:ro" booking-cancellation
# Baking it would tie every retrain to an image rebuild, and would put an
# 11 MB binary into version control to make the build reproducible.
VOLUME /app/models

# Runs unprivileged. A container that only reads a model and answers HTTP has
# no reason to be able to write to its own filesystem as root.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
