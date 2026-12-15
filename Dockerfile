# Note: PRD Section 9 drafted Python 3.11, while the pinned NumPy/SciPy/scikit-learn
# releases in requirements.txt require Python >= 3.12. Using 3.13-slim matches the
# verified virtual environment and preserves exact pinned dependencies.
# For research and wellness use. Not a diagnosis. The treating doctor decides.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MNE_DONTWRITE_HOME=true \
    MNE_LOGGING_LEVEL=ERROR \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY qeeg ./qeeg
COPY run_cli.py worker.py ./

RUN useradd --create-home --shell /bin/sh appuser
USER appuser

ENTRYPOINT ["python", "run_cli.py"]
