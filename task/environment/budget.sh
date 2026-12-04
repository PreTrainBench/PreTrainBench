#!/bin/bash
# Time left, GPUs in use and storage used.
exec /opt/venv/bin/python -m cluster.budget "$@"
