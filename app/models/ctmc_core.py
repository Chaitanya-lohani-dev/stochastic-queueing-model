"""Side-effect-free CTMC primitives used by the HTTP service."""
import numpy as np
from scipy.integrate import solve_ivp


def build_queue_generator(k: int, arrival_rate: float, mu: float) -> np.ndarray:
    if k < 1:
        raise ValueError("k must be at least 1")
    if arrival_rate < 0 or mu < 0:
        raise ValueError("rates must be non-negative")
    matrix = np.zeros((k + 1, k + 1), dtype=float)
    np.fill_diagonal(matrix, -(arrival_rate + mu))
    for i in range(k + 1):
        if i < k:
            matrix[i, i + 1] = arrival_rate
        if i > 0:
            matrix[i, i - 1] = mu
    matrix[0, 0] = -arrival_rate
    matrix[k, k] = -mu
    return matrix


def build_mmpp_generator(k: int, lambda_0: float, lambda_1: float, mu: float, alpha: float, beta: float) -> np.ndarray:
    if alpha < 0 or beta < 0:
        raise ValueError("alpha and beta must be non-negative")
    t0 = build_queue_generator(k, lambda_0, mu)
    t1 = build_queue_generator(k, lambda_1, mu)
    identity = np.eye(k + 1)
    return np.block([[t0 - alpha * identity, alpha * identity], [beta * identity, t1 - beta * identity]])


def validate_generator(Q: np.ndarray, k: int) -> str:
    expected_shape = (2 * (k + 1), 2 * (k + 1))
    if Q.shape != expected_shape:
        return f"Error: expected generator shape {expected_shape}."
    if not np.allclose(Q.sum(axis=1), 0):
        return "Error: generator rows must sum to zero."
    if not np.all(np.diag(Q) <= 0):
        return "Error: diagonal entries must be non-positive."
    mask = ~np.eye(Q.shape[0], dtype=bool)
    if not np.all(Q[mask] >= 0):
        return "Error: off-diagonal entries must be non-negative."
    if not np.isfinite(Q).all():
        return "Error: generator contains non-finite values."
    return "Validation successful: the generator matrix Q is valid."


def solve_forward_equation(Q, p_initial, time_points):
    Q = np.asarray(Q, dtype=float)
    p_initial = np.asarray(p_initial, dtype=float)
    time_points = np.asarray(time_points, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")
    if p_initial.shape != (Q.shape[0],):
        raise ValueError("initial probability vector has incorrect size")
    if np.any(p_initial < 0) or not np.isclose(p_initial.sum(), 1):
        raise ValueError("initial probabilities must be non-negative and sum to 1")
    if not np.all(np.isfinite(Q)) or not np.allclose(Q.sum(axis=1), 0):
        raise ValueError("Q must be finite and have rows summing to zero")
    if time_points.ndim != 1 or len(time_points) < 2 or time_points[0] < 0 or np.any(np.diff(time_points) <= 0):
        raise ValueError("time_points must be increasing, non-negative, and contain at least two values")

    result = solve_ivp(lambda _t, p: Q.T @ p, (time_points[0], time_points[-1]), p_initial,
                       t_eval=time_points, method="DOP853", rtol=1e-9, atol=1e-11)
    if not result.success:
        raise RuntimeError(result.message)
    return result.y.T
