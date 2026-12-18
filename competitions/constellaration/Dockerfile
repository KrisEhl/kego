FROM python:3.12-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build libnetcdf-dev libnetcdf-c++4-dev liblapack-dev libopenblas-dev libeigen3-dev gfortran && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir constellaration==0.2.6 pyarrow huggingface_hub
WORKDIR /work
