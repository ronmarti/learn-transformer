# Shared builder: Poetry lives outside the application venv so it is not copied into production.
FROM python:3.12-slim AS builder

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv

ENV PATH="$VIRTUAL_ENV/bin:$PATH"
WORKDIR /app

RUN python -m venv "$VIRTUAL_ENV"
RUN /usr/local/bin/python -m pip install --no-cache-dir poetry==2.5.3
COPY pyproject.toml poetry.toml poetry.lock ./

# CPU-only PyTorch.
FROM builder AS prod-cpu-base
RUN poetry install --only main --extras cpu --no-interaction --no-ansi --no-cache --no-root \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is None, 'CPU image must not load CUDA PyTorch'"

# CUDA PyTorch; the wheels bundle the CUDA runtime, so the host only needs the NVIDIA driver.
FROM builder AS prod-gpu-base
RUN poetry install --only main --extras cuda --no-interaction --no-ansi --no-cache --no-root \
    && python -m pip check \
    && python -c "import torch; assert torch.version.cuda is not None, 'GPU image must load CUDA PyTorch'"

FROM python:3.12-slim AS runtime

ENV VIRTUAL_ENV=/opt/venv \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
WORKDIR /app
# Arguments after the image name replace CMD, e.g. `--max-epochs 50`.
ENTRYPOINT ["python", "-m", "training.train"]
CMD []

FROM runtime AS prod-gpu
# Tell the NVIDIA container runtime to mount the driver libraries for compute workloads.
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
COPY --from=prod-gpu-base /opt/venv /opt/venv
COPY . ./

# Keep prod-cpu last so a plain `docker build .` still produces the CPU image.
FROM runtime AS prod-cpu
COPY --from=prod-cpu-base /opt/venv /opt/venv
COPY . ./
