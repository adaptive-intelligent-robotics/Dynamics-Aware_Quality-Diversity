#!/usr/bin/env python3
"""Compare DA-QD and MAP-Elites log_file.dat runs (archive size = coverage, QD score).

Usage: python3 docker/compare.py <daqd_log_dir> <me_log_dir> [<more_dirs>...]

log_file.dat columns: DA-QD  gen n_evals n_model_evals archive_size best sum_fit ...
                      ME     gen n_evals archive_size best sum_fit ...
Fitness is -|yaw error| in [-pi, 0]; the QD score is normalised as in the authors' analysis.py
(qd_score_norm): sum(1 + fit / pi) = (sum_fit + pi * archive_size) / pi, i.e. each skill counts 0..1.
"""
import math
import os
import sys

import numpy as np


def load(log_dir):
    data = np.loadtxt(os.path.join(log_dir, "log_file.dat"), ndmin=2)
    if data.shape[1] >= 14:  # model-based log has n_model_evals in column 2
        evals, size, sum_fit, model_evals = data[:, 1], data[:, 3], data[:, 5], data[:, 2]
    else:
        evals, size, sum_fit, model_evals = data[:, 1], data[:, 2], data[:, 4], np.zeros(len(data))
    qd = (sum_fit + math.pi * size) / math.pi
    return evals, size, qd, model_evals


def evals_to_reach(evals, values, target):
    hit = np.nonzero(values >= target)[0]
    return int(evals[hit[0]]) if len(hit) else None


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    runs = {d: load(d) for d in sys.argv[1:]}
    ref_dir = sys.argv[1]
    ref_evals, ref_size, ref_qd, ref_model = runs[ref_dir]
    print("[compare] run | real evals | model evals | archive size | QD score (normalised)")
    for d, (evals, size, qd, model) in runs.items():
        print("[compare] {} | {} | {} | {} | {:.1f}".format(d, int(evals[-1]), int(model[-1]),
                                                           int(size[-1]), qd[-1]))
    print("[compare] at equal real-evaluation budgets:")
    for budget in sorted(set([1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, int(ref_evals[-1])])):
        row = []
        for d, (evals, size, qd, _) in runs.items():
            idx = np.nonzero(evals <= budget)[0]
            if len(idx) == 0 or evals[-1] < budget:
                row.append("-")
            else:
                row.append("{}:{}".format(int(size[idx[-1]]), int(qd[idx[-1]])))
        if any(r != "-" for r in row):
            print("[compare]   {:>7} evals  size:qd  {}".format(budget, "  ".join(row)))
    target_size, target_qd = ref_size[-1], ref_qd[-1]
    for d, (evals, size, qd, _) in runs.items():
        if d == ref_dir:
            continue
        n_size = evals_to_reach(evals, size, target_size)
        n_qd = evals_to_reach(evals, qd, target_qd)
        for name, n in (("archive size", n_size), ("QD score", n_qd)):
            if n is None:
                print("[compare] {} never reaches the reference final {} within {} evals "
                      "(ratio > {:.1f}x)".format(d, name, int(evals[-1]), evals[-1] / ref_evals[-1]))
            else:
                print("[compare] {} reaches the reference final {} after {} evals "
                      "(ratio {:.1f}x)".format(d, name, n, n / ref_evals[-1]))


if __name__ == "__main__":
    main()
