#!/usr/bin/env bash
# Use the active Python/vLLM environment and explicitly configured local weights.
set -euo pipefail
exec "${EMBEDDING_PYTHON:-python3}" -m streaming_agent.launch_embedding
