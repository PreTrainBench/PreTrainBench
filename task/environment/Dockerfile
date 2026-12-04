FROM {{base_image}}

{{image_steps}}

# Client for the GPU cluster (Python package `cluster`) and the `gpu` command (bin/ is generated
# by the launcher).
COPY cluster_client /opt/cluster_client
RUN uv pip install --python /opt/venv/bin/python --no-cache /opt/cluster_client
COPY bin/ /usr/local/bin/
RUN chmod +x /usr/local/bin/*
# `bash budget.sh` from the agent's working directory: time left.
COPY budget.sh /root/budget.sh

WORKDIR /root
