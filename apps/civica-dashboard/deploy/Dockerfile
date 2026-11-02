# syntax=docker/dockerfile:1
# One image for both containers (compose.yaml): the service and the dashboard.
# Build context: the repository root.
#
#   docker compose -f apps/civica-dashboard/deploy/compose.yaml build

FROM python:3.13-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.7.17 /uv /usr/local/bin/uv
# git: forecastlib is a git dependency
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY packages packages
COPY apps apps
# The dashboard's dependencies exactly as locked, but torch as its CPU build:
# the lock's PyPI torch pulls ~20 CUDA packages (several GB) and the service
# only runs inference (~2.5 s on CPU). Everything is pinned in the export, so
# both installs run with --no-deps.
RUN uv export --frozen --package civica-dashboard --no-dev --no-hashes --no-editable \
        -o /tmp/requirements.txt \
    && torch=$(sed -n 's/^torch==\([^ ;]*\).*/\1/p' /tmp/requirements.txt) \
    && grep -vE '^(torch|triton)==|^(nvidia|cuda)-' /tmp/requirements.txt > /tmp/requirements-cpu.txt \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv --no-deps \
        --index-url https://download.pytorch.org/whl/cpu "torch==${torch}" \
    && uv pip install --python /opt/venv --no-deps -r /tmp/requirements-cpu.txt


FROM python:3.13-slim-bookworm
# libexpat1: rasterio's bundled GDAL links the system's (the only system
# library the wheels need that the slim image lacks; numba's optional tbb /
# omp thread pools also miss theirs and fall back to its own)
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib \
    GEMS_DATA_ROOT=/srv/gwl/cache GEMS_LOGS_ROOT=/srv/gwl/cache/logs \
    USER=gwl LOGNAME=gwl TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor
# The containers run as the data folder's owner (GWL_UID), a uid the image has
# no user entry for: getpass.getuser() -- which torch calls on import to name
# its cache folder -- then needs USER / LOGNAME, or it raises.
# The data folder is mounted here: gwl.sqlite, the model bundle, service.yaml
# (``python -m civica_forecasting.package`` writes them; the config's paths are
# relative to this folder) and cache/, where the service keeps what it can
# download again (ERA5 month files, DMI / IFS / ENS extracts).
WORKDIR /srv/gwl
EXPOSE 8050
CMD ["civica-service", "--config", "/srv/gwl/service.yaml"]
