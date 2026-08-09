
#!/usr/bin/env bash
set -euo pipefail

VERSION=${1:-v1.0}
PYTHONPATH="$(dirname "$0")/..:${PYTHONPATH:-}" \
python tools/create_data.py nuscenes --root-path ./data/nuscenes \
       --out-dir ./data/infos \
       --extra-tag nuscenes \
       --version "$VERSION" \
       --canbus ./data/nuscenes
