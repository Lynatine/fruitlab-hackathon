#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -d .fruitlab/source/rfdetr-train ] && [ -d .fruitlab/source/clip ]; then
    export PYTHONPATH="$PWD/.fruitlab/source/rfdetr-train:$PWD/.fruitlab/source/clip${PYTHONPATH:+:$PYTHONPATH}"
fi
export HF_HUB_OFFLINE=1
export MPLCONFIGDIR="$PWD/.fruitlab/web/matplotlib"
mkdir -p "$MPLCONFIGDIR"
exec .venv/bin/python -m fruitlab.web "$@"
