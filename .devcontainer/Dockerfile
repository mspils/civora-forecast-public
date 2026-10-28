FROM ghcr.io/astral-sh/uv:0.7.17 AS uv
#FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04
LABEL name="gemsdk-dev" version="0.0.1" maintainer="Michel Spils <msp@informatik.uni-kiel.de>"

# Non-interactive installs
ENV DEBIAN_FRONTEND=noninteractive
ENV SAGA_VERSION=9.11.3
ENV SAGA_PREFIX=/opt/saga



# Install build dependencies
RUN apt-get update && apt-get install -y \
    wget \
    build-essential \
    cmake \
    git \
    openssh-client \
    screen \
    unzip \
    bzip2 \
    libwxgtk3.2-dev \
    libgdal-dev \
    libgeos-dev \
    libtiff-dev \
    libproj-dev \
    libexpat1-dev \
    libpng-dev \
    libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*
#doesnt exist anymore: libwxgtk3.0-gtk3-dev \

# Download and extract SAGA source
RUN wget https://sourceforge.net/projects/saga-gis/files/SAGA%20-%209/SAGA%20-%20$SAGA_VERSION/saga-$SAGA_VERSION.tar.gz/download -O saga-$SAGA_VERSION.tar.gz \
    && mkdir -p /tmp/saga-src \
    && tar xzf saga-$SAGA_VERSION.tar.gz -C /tmp/saga-src --strip-components=1



# Build SAGA
WORKDIR /tmp/saga-src/saga-gis
RUN mkdir build && cd build \
    && cmake -DCMAKE_INSTALL_PREFIX=$SAGA_PREFIX .. \
    && make -j$(nproc) \
    && make install \
    && rm -rf /tmp/saga-src saga-$SAGA_VERSION.tar.gz



# Configure LD_LIBRARY_PATH
ENV LD_LIBRARY_PATH=$SAGA_PREFIX/lib:$LD_LIBRARY_PATH
ENV PATH=$SAGA_PREFIX/bin:$PATH

# Clean up
#RUN rm -rf /tmp/saga-src saga-$SAGA_VERSION.tar.gz


COPY --from=uv --chown=vscode: /uv /uvx /bin/
WORKDIR /workspaces/gems-dk
RUN useradd -m vscode

USER vscode
# mount point for the per-container venv volume; must exist so the volume inherits vscode ownership
RUN mkdir -p /home/vscode/uv