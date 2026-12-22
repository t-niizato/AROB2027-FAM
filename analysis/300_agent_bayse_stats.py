
import numpy as np

from utils import turning_gain_circularMLE
import argparse
import csv
from scipy.optimize import minimize_scalar

from pathlib import Path
from scipy.spatial import Delaunay
from scipy.optimize import curve_fit
from scipy.special import i0e, i1e
from scipy.stats import linregress


# ============================================================
# 1. Settings
# ============================================================

PATH = Path("data/trajectories/PM_trajectory_N300_kper2p5_kop3.npz")
parser = argparse.ArgumentParser()
parser.add_argument('--trajectory', type=Path, default=PATH)
parser.add_argument('--block', type=int, default=100, help='Block length in sampled frames (10 simulation steps each)')
parser.add_argument('--bootstrap', type=int, default=500)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--refresh', action='store_true')
args = parser.parse_args()
PATH = args.trajectory
OUTPUT_DIR = Path("work/collective")

STEP = 10
N_BINS = 10
MIN_SAMPLES = 30

# Social discrepancy range (degrees)
MIN_ANGLE = 5
MAX_ANGLE = 60

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. Utility functions
# ============================================================

def wrap(angle):
    """Wrap angles to [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


def polarity_to_kappa(P):
    """
    Approximate inverse of:
        P = I1(kappa) / I0(kappa)

    P: mean resultant length (local polarity)
    """
    P = np.clip(np.asarray(P, dtype=float), 0, 0.999999)

    kappa = np.empty_like(P)

    m1 = P < 0.53
    m2 = (P >= 0.53) & (P < 0.85)
    m3 = P >= 0.85

    kappa[m1] = (
        2 * P[m1]
        + P[m1] ** 3
        + 5 * P[m1] ** 5 / 6
    )

    kappa[m2] = (
        -0.4
        + 1.39 * P[m2]
        + 0.43 / (1 - P[m2])
    )

    kappa[m3] = 1 / (
        P[m3] ** 3
        - 4 * P[m3] ** 2
        + 3 * P[m3]
    )

    return kappa


def mean_resultant_length(kappa):
    """I1(kappa) / I0(kappa), computed stably."""
    return i1e(kappa) / i0e(kappa)


def calculate_r2(y, pred):
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return 1 - ss_res / ss_tot


def calculate_aic(y, pred, n_parameters):
    """
    Gaussian-error AIC, up to a common additive constant.
    """
    n = len(y)
    rss = np.sum((y - pred) ** 2)
    rss = max(rss, 1e-15)

    return n * np.log(rss / n) + 2 * n_parameters


# ============================================================
# 3. Candidate models
# ============================================================

def bayesian_model(kappa, kappa0):
    return kappa / (kappa + kappa0)


def hill_model(kappa, K, h):
    return kappa**h / (kappa**h + K**h)


def exponential_model(kappa, a):
    return 1 - np.exp(-a * kappa)



MODELS = {
    "Bayesian-like": {
        "function": bayesian_model,
        "p0": [1.0],
        "bounds": ([1e-8], [np.inf]),
        "parameters": ["kappa0"],
    },
    "Hill": {
        "function": hill_model,
        "p0": [1.0, 1.0],
        "bounds": ([1e-8, 0.01], [np.inf, 10.0]),
        "parameters": ["K", "h"],
    },
    "Exponential": {
        "function": exponential_model,
        "p0": [0.5],
        "bounds": ([1e-8], [np.inf]),
        "parameters": ["a"],
    },
}


# ============================================================
# 4. Load trajectories
# ============================================================

cache = OUTPUT_DIR / 'observations.npz'
stat = PATH.stat()
signature = f'{PATH.name}|{stat.st_size}|{stat.st_mtime_ns}|{STEP}'
use_cache = False
if cache.exists() and not args.refresh:
    with np.load(cache) as c:
        use_cache = str(c['signature']) == signature
if use_cache:
    with np.load(cache) as c:
        social, turn, polarity, frame, neighbor_count = [c[k] for k in ('social','turn','polarity','frame','neighbor_count')]
        T, N, n_frames = [int(c[k]) for k in ('T','N','n_frames')]
else:
    data = np.load(PATH)
    pos = data["pos"]  # (T, 2, N)

    T, _, N = pos.shape
    np.savez(OUTPUT_DIR / "snapshot.npz", pos=pos[35000:35002], frames=[35000, 35001])

    print(f"T = {T}, N = {N}")


    # ============================================================
    # 5. Extract local social information and turning
    # ============================================================

    social_list = []
    turn_list = []
    polarity_list = []
    frame_list = []
    neighbor_list = []

    for t in range(1, T - 1, STEP):

        xy = pos[t].T

        velocity = (pos[t] - pos[t - 1]).T
        velocity_next = (pos[t + 1] - pos[t]).T

        theta = np.arctan2(velocity[:, 1], velocity[:, 0])
        theta_next = np.arctan2(
            velocity_next[:, 1],
            velocity_next[:, 0]
        )

        tri = Delaunay(xy)
        indptr, indices = tri.vertex_neighbor_vertices

        for i in range(N):

            neighbors = indices[indptr[i]:indptr[i + 1]]

            if len(neighbors) == 0:
                continue

            theta_neighbors = theta[neighbors]

            dx = np.mean(np.cos(theta_neighbors))
            dy = np.mean(np.sin(theta_neighbors))

            mu_social = np.arctan2(dy, dx)
            r_social = np.hypot(dx, dy)

            delta_social = wrap(mu_social - theta[i])
            delta_turn = wrap(theta_next[i] - theta[i])

            social_list.append(delta_social)
            turn_list.append(delta_turn)
            polarity_list.append(r_social)
            frame_list.append((t-1)//STEP)
            neighbor_list.append(len(neighbors))


    social = np.asarray(social_list)
    turn = np.asarray(turn_list)
    polarity = np.asarray(polarity_list)

    print(f"Total observations: {len(social):,}")


    frame = np.asarray(frame_list)
    neighbor_count = np.asarray(neighbor_list)
    n_frames = len(range(1, T-1, STEP))
    np.savez_compressed(cache, social=social, turn=turn, polarity=polarity,
                        frame=frame, neighbor_count=neighbor_count, T=T, N=N,
                        n_frames=n_frames, signature=signature)
# ============================================================
# 6. Estimate turning gain for each polarity bin
# ============================================================

bins = np.linspace(0, 1, N_BINS + 1)

valid = (
    (np.abs(np.degrees(social)) >= MIN_ANGLE)
    & (np.abs(np.degrees(social)) <= MAX_ANGLE)
)

p_list = []
beta_list = []
count_list = []
used_bins = []

for k in range(N_BINS):

    mask = (
        valid
        & (polarity >= bins[k])
        & (polarity < bins[k + 1])
    )

    x = social[mask]
    y = turn[mask]

    if len(x) < MIN_SAMPLES:
        continue

    # Circular maximum likelihood
    beta = turning_gain_circularMLE(x, y)

    p_list.append(np.mean(polarity[mask]))
    beta_list.append(beta)
    count_list.append(len(x))
    used_bins.append(k)


p_arr = np.asarray(p_list)
beta_arr = np.asarray(beta_list)
count_arr = np.asarray(count_list)

kappa_arr = polarity_to_kappa(p_arr)

print(f"Valid observations: {np.sum(valid):,}")
print(f"Polarity bins used: {len(p_arr)}")


# ============================================================
# 7. Linear relationship: beta vs polarity
# ============================================================

linear = linregress(p_arr, beta_arr)

print("\n=== Linear relationship ===")
print(f"Slope     = {linear.slope:.4f}")
print(f"Intercept = {linear.intercept:.4f}")
print(f"R²        = {linear.rvalue**2:.4f}")
print(f"p-value   = {linear.pvalue:.4e}")


# ============================================================
# 8. Fit candidate models: beta vs kappa
# ============================================================

fit_results = {}

for name, config in MODELS.items():

    func = config["function"]

    popt, pcov = curve_fit(
        func,
        kappa_arr,
        beta_arr,
        p0=config["p0"],
        bounds=config["bounds"],
        maxfev=20000,
    )

    pred = func(kappa_arr, *popt)

    r2 = calculate_r2(beta_arr, pred)
    aic = calculate_aic(beta_arr, pred, len(popt))

    fit_results[name] = {
        "params": popt,
        "cov": pcov,
        "r2": r2,
        "aic": aic,
        "function": func,
    }


best_aic = min(result["aic"] for result in fit_results.values())

print("\n=== Model comparison ===")

for name, result in fit_results.items():

    param_names = MODELS[name]["parameters"]

    params_text = ", ".join(
        f"{param}={value:.4f}"
        for param, value in zip(param_names, result["params"])
    )

    delta_aic = result["aic"] - best_aic

    print(
        f"{name:15s} "
        f"{params_text:25s} "
        f"R²={result['r2']:.4f}  "
        f"AIC={result['aic']:.3f}  "
        f"Delta AIC={delta_aic:.3f}"
    )


# Block bootstrap: moving blocks of sampled frames, all agents together.
# Precompute cosine objective on a dense beta grid per frame and bin.
# Interpolate the summed objective to avoid repeatedly scanning raw data.
from scipy.interpolate import CubicSpline
if not 1 <= args.block < n_frames or args.bootstrap < 2:
    raise ValueError('Require 1 <= block < number of sampled frames and bootstrap >= 2')
rng = np.random.default_rng(args.seed)
grid = np.linspace(0, 2, 201)
B = args.bootstrap
L = args.block
starts = rng.integers(0, n_frames-L+1, size=(B, int(np.ceil(n_frames/L))))
weights = np.zeros((B,n_frames), dtype=np.float64)
for r in range(B):
    ids = (starts[r,:,None] + np.arange(L)).ravel()[:n_frames]
    weights[r] = np.bincount(ids, minlength=n_frames)
lo, hi = [], []
for k in used_bins:
    mask = valid & (polarity >= bins[k]) & (polarity < bins[k+1])
    x,y,f = social[mask],turn[mask],frame[mask]
    scores = np.stack([np.bincount(f, weights=np.cos(y-g*x), minlength=n_frames) for g in grid], axis=1)
    curves = weights @ scores
    counts = weights @ np.bincount(f,minlength=n_frames)
    estimates = []
    for curve, count in zip(curves,counts):
        if count < MIN_SAMPLES:
            continue
        spline = CubicSpline(grid,curve)
        candidates = np.r_[0.,2.,spline.derivative().roots(extrapolate=False)]
        candidates = candidates[(candidates>=0)&(candidates<=2)]
        estimates.append(candidates[np.argmax(spline(candidates))])
    bounds = np.percentile(estimates,[2.5,97.5]) if len(estimates)>=2 else [np.nan,np.nan]
    lo.append(bounds[0]); hi.append(bounds[1])
    print(f'Bin {k}: bootstrap valid {len(estimates)}/{B}')
lo,hi = np.asarray(lo),np.asarray(hi)

def write_csv(name, header, rows):
    with (OUTPUT_DIR/name).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

write_csv('sample_summary.csv',['metric','value'],[
    ('T',T),('N',N),('sampled_frames',n_frames),('total_observations',len(social)),
    ('valid_observations',int(valid.sum())),('used_observations',int(count_arr.sum())),
    ('mean_neighbors',neighbor_count.mean()),('bins_used',len(p_arr)),
    ('slope',linear.slope),('intercept',linear.intercept),('linear_r2',linear.rvalue**2),
    ('linear_p_naive',linear.pvalue),('block_sampled_frames',L),('bootstrap',B),('seed',args.seed)])
write_csv('bin_stats.csv',['bin','polarity','kappa','beta','count','ci_low','ci_high'],
          zip(used_bins,p_arr,kappa_arr,beta_arr,count_arr,lo,hi))
rows=[]
for name,result in fit_results.items():
    q=len(result['params']); n=len(beta_arr)
    # Include residual variance in parameter count for AICc.
    k=q+1
    aic=result['aic']+2
    aicc=aic+2*k*(k+1)/(n-k-1) if n>k+1 else np.inf
    rows.append([name, '; '.join(f'{a}={b:.8g}' for a,b in zip(MODELS[name]['parameters'],result['params'])),q,result['r2'],aic,aicc])
write_csv('model_stats.csv',['model','parameters','mean_parameters','r2','aic','aicc','delta_aic','delta_aicc'],
          [r+[r[4]-min(x[4] for x in rows),r[5]-min(x[5] for x in rows)] for r in rows])
print(f'Total observations: {len(social):,}; valid: {valid.sum():,}; used: {count_arr.sum():,}')


np.savez(
    OUTPUT_DIR / "fit_results.npz",
    polarity=p_arr,
    kappa=kappa_arr,
    beta=beta_arr,
    counts=count_arr,
    ci_low=lo, ci_high=hi,
)

print(f"\nData saved to: {OUTPUT_DIR}")
