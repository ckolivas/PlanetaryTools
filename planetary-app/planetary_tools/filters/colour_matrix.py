"""3×3 colour correction matrix for linear RGB."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

IDENTITY_MATRIX: list[list[float]] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
]

# Shipped sensor colour-correction matrices (linear RGB).
SENSOR_MATRICES: dict[str, list[list[float]]] = {
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX183": [
        [1.080, -0.037, -0.043],
        [-0.037, 1.059, -0.022],
        [-0.042, -0.029, 1.071],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX224": [
        [1.081, -0.036, -0.045],
        [-0.049, 1.071, -0.022],
        [-0.066, -0.042, 1.108],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX290": [
        [1.072, -0.033, -0.039],
        [-0.044, 1.064, -0.020],
        [-0.052, -0.034, 1.086],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX462": [
        [1.076, -0.029, -0.047],
        [-0.023, 1.040, -0.017],
        [-0.021, -0.022, 1.043],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX485": [
        [1.086, -0.036, -0.050],
        [-0.047, 1.069, -0.022],
        [-0.052, -0.041, 1.093],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX571": [
        [1.065, -0.028, -0.037],
        [-0.038, 1.060, -0.022],
        [-0.036, -0.026, 1.062],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX585": [
        [1.050, -0.022, -0.028],
        [-0.051, 1.067, -0.016],
        [-0.051, -0.025, 1.076],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX662": [
        [1.084, -0.046, -0.038],
        [-0.079, 1.121, -0.042],
        [-0.112, -0.055, 1.167],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX664": [
        [1.051, -0.022, -0.029],
        [-0.049, 1.066, -0.017],
        [-0.045, -0.026, 1.071],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX676": [
        [1.080, -0.045, -0.035],
        [-0.079, 1.122, -0.043],
        [-0.113, -0.076, 1.189],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX678": [
        [1.081, -0.045, -0.036],
        [-0.078, 1.120, -0.042],
        [-0.107, -0.072, 1.179],
    ],
    # Recalculated from the supplied 400–680 nm graph; see docs/sensor-colour-matrices.md.
    "IMX715": [
        [1.087, -0.046, -0.041],
        [-0.078, 1.120, -0.042],
        [-0.111, -0.054, 1.165],
    ],
}

COLOUR_MATRIX_SENSOR_NAMES = frozenset(SENSOR_MATRICES)


def colour_matrix_sensor_presets(
    default_params: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return built-in sensor presets sharing non-matrix defaults with Default."""
    base = {k: v for k, v in deepcopy(default_params).items() if k != "matrix"}
    return {
        name: {**deepcopy(base), "matrix": [row[:] for row in matrix]}
        for name, matrix in SENSOR_MATRICES.items()
    }


def matrix_from_params(params: dict) -> np.ndarray:
    """Return a 3×3 matrix from filter params."""
    raw = params.get("matrix", IDENTITY_MATRIX)
    mat = np.asarray(raw, dtype=np.float64).reshape(3, 3)
    return mat


_IDENTITY_ARRAY = np.array(IDENTITY_MATRIX, dtype=np.float64)
_MATRIX_BLOCK_PIXELS = 65536


def apply_colour_matrix(data: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply [R′, G′, B′] = M × [R, G, B] to linear RGB."""
    rgb = np.asarray(data, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    mat = np.asarray(matrix, dtype=np.float64)
    if np.array_equal(mat, _IDENTITY_ARRAY):
        return rgb.copy()
    flat = rgb.reshape(-1, 3)
    n = flat.shape[0]
    mt = mat.T
    if n <= _MATRIX_BLOCK_PIXELS:
        return (flat @ mt).reshape(rgb.shape).astype(np.float32)
    out = np.empty(rgb.shape, dtype=np.float32)
    flat_out = out.reshape(-1, 3)
    for i in range(0, n, _MATRIX_BLOCK_PIXELS):
        flat_out[i : i + _MATRIX_BLOCK_PIXELS] = np.asarray(flat[i : i + _MATRIX_BLOCK_PIXELS], dtype=np.float64) @ mt
    return out