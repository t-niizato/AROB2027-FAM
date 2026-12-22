import numpy as np
from numba import njit

@njit(cache=True, fastmath=True)
def next_position_vectors_numba(position_2N, angles, theta, interval):
    # position_2N: (2, N)
    # angles: (N, K)
    N, K = angles.shape
    x = np.empty((N, K), dtype=np.float64)
    y = np.empty((N, K), dtype=np.float64)

    for i in range(N):
        x0 = position_2N[0, i]
        y0 = position_2N[1, i]
        th = theta[i]

        for k in range(K):
            # step =  interval + (np.random.random() - 0.5) * interval * 0
            #step = interval + np.cos(angles[i, k]) * 0.1
            ang = angles[i, k] + th
            x[i, k] = x0 + interval * np.cos(ang)
            y[i, k] = y0 + interval * np.sin(ang)

    return x, y

