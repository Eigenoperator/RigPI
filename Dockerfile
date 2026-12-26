# RigPI: headless CPU replication image (Newton 1.6.1, Warp 1.18.0).
#
#   docker build -t rigpi:demo .
#   docker run --rm --cpus=2 --memory=24g rigpi:demo
#
# The default command runs the authors' tests, the revolute example, the
# known-box validation with --check and the free-body example, and prints
# "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
#
# Friction smoothing tests of docker/REPLICATION_LOG.md:
#   docker run --rm --cpus=2 --memory=24g rigpi:demo python docker/box_landscape.py
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10 \
    MPLBACKEND=Agg OMP_NUM_THREADS=2

RUN pip install numpy==2.2.6 \
    && pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

RUN useradd --create-home --uid 1000 rigpi
WORKDIR /opt/rigpi
COPY --chown=rigpi:rigpi . /opt/rigpi
RUN pip install -e ".[dev,viz]" && chown -R rigpi:rigpi /opt/rigpi

USER rigpi
CMD ["python", "docker/demo.py"]
