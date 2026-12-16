# Multi-stage GROMACS 2025.5 + CUDA 12.8 worker for SaladCloud & Vast.ai
# Targets RTX 20xx (sm_75), A100 (sm_80), RTX 30xx (sm_86), RTX 40xx (sm_89), RTX 50xx Blackwell (sm_120)

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ARG GMX_VER=2025.5

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build curl ca-certificates libfftw3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/build
RUN curl -fsSL "https://ftp.gromacs.org/gromacs/gromacs-${GMX_VER}.tar.gz" -o gromacs.tar.gz \
    && tar xzf gromacs.tar.gz \
    && rm gromacs.tar.gz

RUN cmake -S "/tmp/build/gromacs-${GMX_VER}" -B /tmp/build/obj -GNinja \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/opt/gromacs \
      -DGMX_GPU=CUDA \
      -DGMX_CUDA_TARGET_SM="75;80;86;89;120" \
      -DGMX_SIMD=AVX2_256 \
      -DGMX_FFT_LIBRARY=fftw3 \
      -DGMX_MPI=OFF \
      -DGMX_OPENMP=ON \
      -DGMX_DOUBLE=OFF \
      -DGMX_BUILD_UNITTESTS=OFF \
      -DGMX_INSTALL_LEGACY_API=OFF \
    && cmake --build /tmp/build/obj -j"$(nproc)" \
    && cmake --install /tmp/build/obj

FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/gromacs/bin:${PATH}" \
    LD_LIBRARY_PATH="/opt/gromacs/lib:/opt/gromacs/lib64:${LD_LIBRARY_PATH}" \
    GMX_MAXBACKUP=-1

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip libfftw3-single3 libgomp1 curl ca-certificates \
    && pip3 install --no-cache-dir --break-system-packages huggingface_hub \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/gromacs /opt/gromacs
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && chmod +x /usr/local/bin/entrypoint.sh

WORKDIR /work
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
