#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
source activate.sh
python m2_api/collect.py
python m2_api/build.py | tee m2_api/metrics.log
python m2_api/check.py | tee m2_api/check.log
sha256sum m2/{inputs.json,numeric.csv,protocol.py} m2_api/*.py m2_api/*.sh m2_api/*.csv m2_api/results/*.csv m2_api/cache/*.json >m2_api/SHA256SUMS
