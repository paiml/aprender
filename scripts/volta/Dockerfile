# A test tool: it checks the PTX text of our kernels without a GPU. Never shipped in apr.
# Volta (MIT, https://github.com/willtunnels/volta) is built from one pinned commit.
FROM rust:1-bookworm@sha256:e8e9a26557403bec5a37ba8b0c3f57ec0992f984ade7dee820071ab418a86b85
ARG VOLTA_COMMIT=c09155917ae45137c5535f4649982b8e51947e28
ARG CARGO_BUILD_JOBS=3
RUN apt-get update \
    && apt-get install -y --no-install-recommends libz3-dev=4.8.12-3.1 m4=1.4.19-3
RUN git clone https://github.com/willtunnels/volta /volta \
    && git -C /volta checkout --detach "$VOLTA_COMMIT" \
    && cd /volta \
    && cargo build --release --locked -p volta_cli \
    && install target/release/volta /usr/local/bin/volta
COPY rows.sh /usr/local/bin/volta-rows
USER nobody
ENTRYPOINT ["bash", "/usr/local/bin/volta-rows"]
