# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch@sha256:4a85d8cf6fb3a943280960b8948cf4e9b6eca77b4414c68c9b2c7bb863f79b70
FROM ${BASE_IMAGE}

ARG CLANG17_VERSION=1:17.0.6-9ubuntu1

ENV DEBIAN_FRONTEND=noninteractive \
    CC=clang-17 \
    CXX=clang++-17 \
    CMAKE_GENERATOR=Ninja \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        "clang-17=${CLANG17_VERSION}" \
    && test "$(clang-17 --version | sed -n '1s/.*version \([0-9][0-9]*\).*/\1/p')" = "17" \
    && rm -rf /var/lib/apt/lists/*

ARG PHP83_CLI_VERSION=8.3.6-0ubuntu0.24.04.10

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        "php8.3-cli=${PHP83_CLI_VERSION}" \
    && test "$(php -r 'echo PHP_MAJOR_VERSION . "." . PHP_MINOR_VERSION;')" = "8.3" \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.lock /opt/seven-wonders-duel/requirements.lock

# The first runtime needs no Python wheels beyond the digest-pinned NGC image.
# Keeping this command makes future additions fail unless every artifact is hashed.
RUN python -m pip install \
      --disable-pip-version-check \
      --no-deps \
      --require-hashes \
      --requirement /opt/seven-wonders-duel/requirements.lock

LABEL org.opencontainers.image.title="7 Wonders Duel DGX Spark runtime" \
      org.opencontainers.image.base.digest="sha256:4a85d8cf6fb3a943280960b8948cf4e9b6eca77b4414c68c9b2c7bb863f79b70" \
      org.opencontainers.image.version="25.11-v1"
