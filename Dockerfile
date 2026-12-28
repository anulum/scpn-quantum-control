# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Container reproduction image

# PURPOSE: reproduction / CI test image — NOT a production runtime.
# This image exists to run the test suite in a clean, pinned container
# (its default CMD is pytest, and .github/workflows/docker.yml builds it
# and runs the tests inside — it is never pushed to a registry). It
# therefore deliberately ships tests/, docs/, paper/, notebooks/, data/,
# and CI fixtures. The final image installs a compiled scpn_quantum_engine
# wheel produced in a separate, digest-pinned builder stage so native custody
# and parity tests exercise real extension behaviour. The pinned Rust toolchain
# and cached WASM dependencies also support actual build-tool acceptance tests.
# Do NOT slim this into a runtime image — slimming would defeat its only
# job (reproducing the full test run). For a production deployment, install
# the published wheel (`pip install scpn-quantum-control`) into your own
# base image instead of reusing this one.

FROM ghcr.io/pyo3/maturin:v1.17.1@sha256:0187f355defe5eefc512a3ec3db3bad912244a666738a5d95bc49143839a3b6d AS native-builder

WORKDIR /build
COPY scpn_quantum_engine/ scpn_quantum_engine/
# The image puts only CPython 3.9-3.13 on PATH; its manylinux base also ships
# 3.15 under /opt/python, which the runtime stage below uses.
RUN maturin build \
    --release \
    --locked \
    --manifest-path scpn_quantum_engine/Cargo.toml \
    --features extension-module \
    --interpreter /opt/python/cp315-cp315/bin/python3.15 \
    --out /wheels

FROM rust:1.100.1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS wasm-builder

WORKDIR /build/studio_wasm_kernel
COPY rust-toolchain.toml /build/rust-toolchain.toml
COPY scpn_quantum_engine/studio_wasm_kernel/ ./
# The bundle tool tests build the program-AD kernel too. Its locked packages are
# fetched here, so that the tests do not depend on the package registry.
COPY scpn_quantum_engine/program_ad_replay/ /build/program_ad_replay/
COPY scpn_quantum_engine/studio_program_ad_wasm/ /build/studio_program_ad_wasm/
RUN rustup component add rustfmt clippy \
    && rustup target add wasm32-unknown-unknown \
    && cargo build --release --locked --target wasm32-unknown-unknown \
    && cargo fetch --locked --manifest-path /build/studio_program_ad_wasm/Cargo.toml

FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a

LABEL org.opencontainers.image.title="scpn-quantum-control"
LABEL org.opencontainers.image.description="NISQ quantum simulation of coupled Kuramoto oscillator networks"
LABEL org.opencontainers.image.source="https://github.com/anulum/scpn-quantum-control"
LABEL org.opencontainers.image.licenses="AGPL-3.0-or-later"

RUN useradd --create-home sqc
WORKDIR /app

# QuTiP and PyYAML ship no CPython 3.15 wheels yet; their sources need C and C++.
# The wait for the servers of the browser journeys asks them with curl.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git gcc g++ libc6-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=wasm-builder /usr/local/rustup /opt/rustup
COPY --from=wasm-builder /usr/local/cargo /home/sqc/.cargo
ENV RUSTUP_HOME=/opt/rustup
ENV CARGO_HOME=/home/sqc/.cargo
ENV PATH=/home/sqc/.cargo/bin:$PATH
RUN chown -R sqc:sqc /home/sqc/.cargo

COPY .pre-commit-config.yaml pyproject.toml mkdocs.yml requirements.txt requirements-dev.txt README.md LICENSE ROADMAP.md ./
# The changelog, public-claim, and rendered-docs-header guards read these
# root documents.
COPY CHANGELOG.md VALIDATION.md RESULTS_SUMMARY.md CAPABILITIES_AND_USECASES.md REUSE.toml ./
COPY ARCHITECTURE.md CONTRIBUTING.md DEPRECATIONS.md CONTRIBUTORS.md GOVERNANCE.md NOTICE.md SUPPORT.md ./
COPY requirements-ci-cross-platform-smoke.txt requirements-ci-py312-linux.txt requirements-ci-py313-linux.txt requirements-ci-py315-linux.txt requirements-ci-studio-platform.txt ./
# Workflow audits inspect the browser lock without installing Chromium here.
COPY requirements-ci-studio-browser.txt ./
# Supply-chain contract tests validate the human-reviewed inputs that generate
# the minimal-install and Quimb hash closures; the provider SDK lane test
# compares the minimal-install inputs of every SDK Python.
COPY requirements-ci-minimal-install-py312-linux.in requirements-ci-minimal-install-py313-linux.in requirements-ci-minimal-install-py315-linux.in requirements-ci-quimb-py315-linux.in ./
COPY requirements-ci-minimal-install-py312-linux.txt requirements-ci-minimal-install-py313-linux.txt requirements-ci-minimal-install-py315-linux.txt requirements-ci-quimb-py315-linux.txt ./
# The SDK cohort completeness guard inspects all reference inputs and locks.
COPY requirements-ci-sdk-*.in requirements-ci-sdk-*.txt ./
# Optional-runtime contract tests inspect these locks without installing the
# heavyweight runtimes in the reproduction image.
COPY requirements-ci-torch-cpu-py313-linux.txt ./
COPY requirements-ci-jax-py315-linux.txt requirements-ci-torch-cpu-py315-linux.txt ./
COPY requirements-ci-native-ad-py313-linux.txt ./
# Reproduction audits inspect these workflow inputs without installing them.
COPY requirements-ci-julia-tier.txt requirements-integration-sc-neurocore.txt requirements-integration-scpn-fusion.txt requirements-publish.txt rust-toolchain.toml ./
# The workflow environment audit reads the lock of every tool a job installs;
# the shell-lint, licence-lint and mutation tools are not installed here.
COPY requirements-ci-shell-lint.txt requirements-ci-licence-lint.txt requirements-ci-mutation.txt ./
# The supply-chain contracts read the topology and cross-validation locks and their inputs.
COPY requirements-ci-topology-py313-linux.in requirements-ci-topology-py313-linux.txt ./
COPY requirements-ci-xvalidate-py312-linux.in requirements-ci-xvalidate-py312-linux.txt ./
COPY src/ src/
COPY experimental_workers/ experimental_workers/
COPY oscillatools/src/ oscillatools/src/
# The standalone-package decision and real wheel tests require the complete
# Hatchling metadata pair, including the README declared by its pyproject.
COPY oscillatools/pyproject.toml oscillatools/pyproject.toml
COPY oscillatools/README.md oscillatools/README.md
# The Kuramoto convention matrix names the sibling's own tests; without them
# the generated convention page drifts. The image runs only `tests/`.
COPY oscillatools/tests/ oscillatools/tests/
# The archive-metadata test checks both Zenodo records against the Zenodo
# relation-type vocabulary.
COPY .zenodo.json ./
COPY oscillatools/.zenodo.json oscillatools/.zenodo.json
# Cross-language documentation contract tests inspect the pinned TypeDoc
# command and version, and the supply-chain tests the web lock with its
# overrides and patches, without installing the Studio frontend in this image.
COPY studio-web/package.json studio-web/pnpm-lock.yaml studio-web/pnpm-workspace.yaml studio-web/
COPY studio-web/patches/ studio-web/patches/
# The shared contract ownership check requires every declared consumer of a
# contract to exist as a file: the TypeScript contract modules, the program
# compiler pair and the WebAssembly kernel crate. The inputs of both kernels
# also support the build-tool acceptance tests.
COPY studio-web/src/shared/contracts/ studio-web/src/shared/contracts/
COPY studio-web/src/modules/programs/programCompiler.ts studio-web/src/modules/programs/programCompiler.test.ts studio-web/src/modules/programs/
COPY scpn_quantum_engine/studio_wasm_kernel/ scpn_quantum_engine/studio_wasm_kernel/
COPY scpn_quantum_engine/studio_program_ad_wasm/ scpn_quantum_engine/studio_program_ad_wasm/

ENV PYTHONPATH=/app/src:/app/oscillatools/src:/app
ENV XDG_CACHE_HOME=/home/sqc/.cache
ENV XDG_CONFIG_HOME=/home/sqc/.config
ENV MPLCONFIGDIR=/home/sqc/.config/matplotlib
# Amazon Braket imports its default simulator during adapter collection; Numba
# cache locators can fail in copied container layers, so Docker CI disables JIT.
ENV NUMBA_DISABLE_JIT=1

RUN pip install --no-cache-dir --require-hashes -r requirements-ci-py315-linux.txt \
    && pip install --no-cache-dir --no-deps --require-hashes -r requirements-ci-studio-platform.txt

COPY --from=native-builder /wheels/ dist/
RUN pip install --no-cache-dir --no-deps dist/*.whl \
    && python -c "import scpn_quantum_engine as engine; assert hasattr(engine, 'MlDsaSigningKey')"

# Tests that record the installed distribution version need the package's
# metadata, as the hosted test jobs provide it. The sources under /app/src
# remain the imported copy.
RUN pip install --no-cache-dir --no-deps -e . \
    && python -c "from importlib.metadata import version; version('scpn-quantum-control')"

COPY tests/ tests/
COPY tools/ tools/
COPY .github/workflows/ .github/workflows/
COPY .github/actions/ .github/actions/
COPY .github/dependabot.yml .github/dependabot.yml
# The static Rust-inventory, dependency-evidence, and kernel-execution audits
# read the engine crate manifest, its locked dependency graph, and every
# in-tree pyo3-featured member crate the bounded program-AD replay extraction
# introduced. Ship those inputs alongside the primary crate.
# Without its guard file, Python imports this source folder as an engine that has
# no functions.
COPY scpn_quantum_engine/__init__.py scpn_quantum_engine/__init__.py
COPY scpn_quantum_engine/Cargo.toml scpn_quantum_engine/Cargo.toml
COPY scpn_quantum_engine/Cargo.lock scpn_quantum_engine/Cargo.lock
COPY scpn_quantum_engine/src/ scpn_quantum_engine/src/
COPY scpn_quantum_engine/benches/ scpn_quantum_engine/benches/
COPY scpn_quantum_engine/program_ad_replay/src/ scpn_quantum_engine/program_ad_replay/src/
COPY scpn_quantum_engine/program_ad_replay/Cargo.toml scpn_quantum_engine/program_ad_replay/Cargo.toml
COPY scpn_quantum_engine/tests/ scpn_quantum_engine/tests/
COPY scpn_quantum_engine/fuzz/ scpn_quantum_engine/fuzz/
COPY docs/ docs/
COPY paper/ paper/
COPY examples/ examples/
COPY notebooks/ notebooks/
COPY results/ results/
# `data/` holds curated hardware-result JSONs that
# `tests/test_phase1_dla_parity_reproduces.py` asserts against; the
# reproducer ERRORs out without the fixture. `scripts/` holds the
# analysis module the reproducer imports.
COPY data/ data/
COPY figures/ figures/
COPY scripts/ scripts/
# `benchmarks/` holds the committed regression baselines + threshold policies
# that the tier-benchmark and native-speedup gate guards read live-tree
# (tests/test_tier_benchmark_regression_gate.py fails closed without them).
COPY benchmarks/ benchmarks/

# Git-backed repository-policy audits need an index, but the host .git tree,
# history, remotes, objects, and credentials are deliberately excluded from the
# build context. Apply the repository ignore contract, then create a
# credential-free synthetic Git index over the curated tracked files copied
# above. Ignored fixtures remain readable without becoming policy inputs.
COPY Dockerfile Dockerfile
COPY .gitignore .gitignore
RUN git init -q \
    && git add -A \
    && chown -R sqc:sqc /app

RUN mkdir -p /home/sqc/.cache/pytest /home/sqc/.config/matplotlib \
    && chown -R sqc:sqc /home/sqc/.cache /home/sqc/.config

USER sqc

HEALTHCHECK --interval=60s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import scpn_quantum_control; print('OK')"

# Skip slow, hardware, private-corpus, and machine-dependent performance tests by default.
# Exhaustive public imports run in the required CPU framework CI profile.
CMD ["pytest", "tests/", "-v", "--tb=short", "-o", "cache_dir=/home/sqc/.cache/pytest", "-m", "not slow and not hardware and not internal_corpus and not performance and not framework_imports"]
