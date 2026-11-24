#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-$(mktemp -d)}"

"$PYTHON" "$ROOT/scripts/plot_figure2.py"
"$PYTHON" "$ROOT/scripts/plot_figure3.py"
"$PYTHON" "$ROOT/scripts/plot_figures_4_5.py"
"$PYTHON" "$ROOT/scripts/plot_hpab_supplement.py"
