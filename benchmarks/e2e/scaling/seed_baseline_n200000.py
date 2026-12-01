# SPDX-License-Identifier: GPL-3.0-or-later
"""Seed baseline at 200k (main-controller addition 2026-11-29): reuse evaluate.seed_baseline with n=200000.
usage: python -I -B seed_baseline_n200000.py SCALING_DIR   (SCALING_DIR holds runs/ and results/)"""
import sys
from pathlib import Path
if sys.argv[1:2] in (['-h'], ['--help']) or len(sys.argv) - 1 != 1:  # usage guard (repository copy)
    print(__doc__)
    sys.exit(0 if sys.argv[1:2] in (['-h'], ['--help']) else 2)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate
B = Path(sys.argv[1])
sb, _ = evaluate.seed_baseline(B, n=200000)
sb.to_csv(B / 'results' / 'seed_baseline_n200000.csv', index=False)
print(sb.to_string())
