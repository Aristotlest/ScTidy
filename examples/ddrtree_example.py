"""Synthetic DDRTree example: no real data and no automatic result saving."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sctidy.trajectory.ddrtree import ddrtree

rng = np.random.default_rng(71)
t = np.linspace(0, 1, 30)
latent = np.hstack([np.vstack([t, np.zeros_like(t)]),
                    np.vstack([1+t, t]), np.vstack([1+t, -t])])
expression = rng.normal(size=(5, 2)) @ latent
expression += rng.normal(scale=.008, size=expression.shape)
expression -= expression.mean(axis=1, keepdims=True)
trajectory = ddrtree(expression, dimensions=2, n_centers=15, max_iter=100,
                     sigma=.02, lambda_value=1, gamma=10, tol=1e-6, random_seed=42,
                     max_memory_bytes=256 * 1024**2)
print('DDRTree convergence:', trajectory['converged'])
print('Completed updates:', trajectory['n_iter'])
print('Estimated dense working bytes:', trajectory['diagnostics']['estimated_memory_bytes'])
print('Objective initial/final:', trajectory['objective_vals'][[0, -1]])
degree = np.asarray(trajectory['adjacency'].sum(axis=1)).ravel()
print('Tree leaves/branch points:', int(sum(degree == 1)), int(sum(degree > 2)))
# trajectory['Z']: continuous cell coordinates; trajectory['Y']: principal points.
# Root, pseudotime, State and branch assignment are a separate ordering layer.
