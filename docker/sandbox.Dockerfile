# Isolated Rust verification sandbox.
# Runs with --network none / read-only rootfs; untrusted code is executed as user "runner".
FROM rust:1-slim

# C/C++ toolchain for crates with native build scripts (cc / cmake / nasm), as on CI runners
RUN apt-get update \
    && apt-get install -y --no-install-recommends g++ make cmake nasm pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN rustup component add clippy rustfmt \
    && cargo install --locked cargo-mutants \
    && rm -rf /usr/local/cargo/registry \
    && useradd --create-home --uid 10001 runner \
    && rustc --version && clippy-driver --version

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH

WORKDIR /work
CMD ["sleep", "infinity"]
