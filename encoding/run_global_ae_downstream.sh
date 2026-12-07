#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$repo_dir"
exec "${GLOBAL_AE_DOWNSTREAM_PYTHON:-python}" -u -m encoding.global_ae_downstream "$@"
