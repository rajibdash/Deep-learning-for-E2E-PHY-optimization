# Image for the e2e-phy command line.
#
# Default build: NumPy-only runtime (evaluation of bundles, baselines, registry, serving, monitoring).
#   docker build -t e2e-phy .
# Training build (adds TensorFlow):
#   docker build -t e2e-phy:train --build-arg EXTRAS=train-cpu .
FROM python:3.12-slim

ARG EXTRAS=""
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".${EXTRAS:+[$EXTRAS]}"
COPY configs ./configs

# Outputs go to /app/runs; mount a volume there to keep them.
RUN useradd --create-home --uid 10001 phy && mkdir /app/runs && chown phy:phy /app/runs
USER phy

EXPOSE 8080
ENTRYPOINT ["e2e-phy"]
CMD ["--help"]
