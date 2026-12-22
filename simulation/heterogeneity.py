import numpy as np
from scipy.stats import vonmises

def vonmises_hetero_angles(num_sections, kappa=1.0, mu=0.0):
    ## kappaは1.5以上だとほぼ意味をなさないのでそれ以下にすること
    ## kappaが0の時は完全に一様分布になる
    theta = np.linspace(-np.pi, np.pi, num_sections + 1)

    # von Mises の CDF をそのまま評価（正規化済み）
    # cdf ∈ [0,1]
    cdf = vonmises.cdf(theta, kappa, loc=mu)

    # CDF を [-π, π] に線形マップ（元コードと同じ操作）
    angles = -np.pi + 2 * np.pi * cdf

    return angles

