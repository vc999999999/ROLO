FROM rolo-p0:1
USER root
RUN mkdir -p /state/tmp && chmod 1777 /state/tmp \
 && apt-get -o Acquire::Retries=3 update \
 && apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
    ca-certificates chromium fonts-wqy-zenhei python3-venv \
 && python3 -m venv --system-site-packages /opt/runner \
 && /opt/runner/bin/pip install --no-cache-dir --only-binary=:all: playwright==1.55.0 \
 && rm -rf /var/lib/apt/lists/* /state/tmp/*
ENV PATH=/opt/runner/bin:$PATH
USER 10001:10001
