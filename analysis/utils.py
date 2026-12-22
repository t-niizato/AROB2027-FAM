import numpy as np
from scipy.optimize import minimize_scalar


def turning_gain_circularMLE(x, y):
    """
    Estimate turning gain beta by circular maximum likelihood.

    Model:
        y ~ von Mises(beta * x, kappa_response)

    Returns:
        beta (0 <= beta <= 2)
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def objective(beta):
        return -np.mean(np.cos(y - beta * x))

    result = minimize_scalar(
        objective,
        bounds=(0.0, 2.0),
        method="bounded",
        options={"xatol": 1e-8},
    )

    if not result.success:
        raise RuntimeError(result.message)

    return float(result.x)