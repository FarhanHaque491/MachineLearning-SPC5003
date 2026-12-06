"""Run all four models one after the other with their default settings.

    python scripts/run_all.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_cnn
import run_linear_regression
import run_logistic_regression
import run_mlp

if __name__ == "__main__":
    for module in [run_linear_regression, run_logistic_regression, run_mlp, run_cnn]:
        print("=" * 70)
        module.main([])   # [] = use the default arguments, ignoring this script's own command line
