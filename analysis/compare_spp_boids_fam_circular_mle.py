#!/usr/bin/env python3
"""Six-neighbor SPP / Boids / FAM comparison using circular MLE.

Use six shared headings, a regular FAM ring and independent Boid disk positions.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e
from utils import turning_gain_circularMLE
from fam_single_agent_cpu import evaluate_focal_options, make_random_options

N_NEIGHBORS = 6  # Confirmed experiment setting, also stored in shared_inputs.npz
FOCAL_THETA = 0.0
FOCAL_POSITION = np.array([0.0, 0.0])
MU_TARGETS_DEG = np.arange(10.0, 61.0, 10.0)
KAPPA_TARGETS = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0])
N_REPEATS = 800
KAPPA_BINS = np.array([0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, np.inf])
NEIGHBOR_RADIUS = 6.25  # FAM ring radius
BOIDS_DISK_RADIUS = 10.0  # Original Boids random-position sampling radius
R_REPULSION, R_ALIGNMENT, R_ATTRACTION = 1.0, 6.7205358, 10.0
OPTION_NUMBER, OPTION_KAPPA = 60, 3.0


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def polarity_to_kappa(p):
    """Original SPP approximation to the inverse mean resultant length."""
    p = np.clip(np.asarray(p, dtype=float), 0.0, 0.999999)
    k = np.empty_like(p)
    a = p < 0.53
    b = (p >= 0.53) & (p < 0.85)
    c = p >= 0.85
    k[a] = 2*p[a] + p[a]**3 + 5*p[a]**5/6
    k[b] = -0.4 + 1.39*p[b] + 0.43/(1-p[b])
    k[c] = 1/(p[c]**3 - 4*p[c]**2 + 3*p[c])
    return k


def generate_inputs(seed):
    rng = np.random.default_rng(seed)
    mu_grid, kappa_grid = np.meshgrid(np.deg2rad(MU_TARGETS_DEG), KAPPA_TARGETS, indexing='ij')
    mu_input = np.repeat(mu_grid.ravel(), N_REPEATS)
    kappa_input = np.repeat(kappa_grid.ravel(), N_REPEATS)
    n = len(mu_input)
    headings = rng.vonmises(mu_input[:, None], kappa_input[:, None], size=(n, N_NEIGHBORS))
    before = np.arctan2(np.sin(headings).mean(axis=1), np.cos(headings).mean(axis=1))
    headings = wrap(headings + wrap(mu_input-before)[:, None])
    phi = 2*np.pi*np.arange(N_NEIGHBORS)/N_NEIGHBORS
    ring = NEIGHBOR_RADIUS*np.column_stack((np.cos(phi), np.sin(phi)))
    positions = np.broadcast_to(ring, (n, N_NEIGHBORS, 2)).copy()
    # Boids ONLY: original uniform-area random positions in a radius-10 disk.
    angles = rng.uniform(0.0, 2*np.pi, size=(n, N_NEIGHBORS))
    radii = BOIDS_DISK_RADIUS * np.sqrt(rng.random((n, N_NEIGHBORS)))
    boid_positions = np.stack((radii*np.cos(angles), radii*np.sin(angles)), axis=-1)
    sx, sy = np.cos(headings).mean(axis=1), np.sin(headings).mean(axis=1)
    social = wrap(np.arctan2(sy, sx) - FOCAL_THETA)
    kappa = polarity_to_kappa(np.hypot(sx, sy))
    return dict(neighbor_headings=headings, neighbor_positions=positions,
                boid_neighbor_positions=boid_positions,
                mu_input=mu_input, kappa_input=kappa_input,
                kappa_realized=kappa, social_discrepancy=social, kappa_bins=KAPPA_BINS,
                neighbor_radius=np.array(NEIGHBOR_RADIUS), geometry=np.array(f"fam_six_agent_regular_ring"),
                boid_disk_radius=np.array(BOIDS_DISK_RADIUS))


def boid_step(positions, headings):
    distances = np.linalg.norm(positions, axis=1)
    repulsion = np.zeros(2)
    alignment = np.zeros(2)
    attraction = np.zeros(2)
    for i, d in enumerate(distances):
        if d < 1e-12:
            continue
        if d < R_REPULSION:
            repulsion -= positions[i] / d
        elif d < R_ALIGNMENT:
            alignment += [np.cos(headings[i]), np.sin(headings[i])]
        elif d < R_ATTRACTION:
            attraction += positions[i] / d
    v = repulsion + alignment + attraction
    return float(np.arctan2(v[1], v[0])) if np.linalg.norm(v) >= 1e-12 else FOCAL_THETA


_FAM_HEADINGS = None
_FAM_POSITIONS = None


def init_fam_worker(input_file):
    global _FAM_HEADINGS, _FAM_POSITIONS
    with np.load(input_file, allow_pickle=False) as z:
        _FAM_HEADINGS = z['neighbor_headings']
        _FAM_POSITIONS = z['neighbor_positions']


def fam_trial(t):
    options = make_random_options(n_agents=N_NEIGHBORS+1,
                                  option_number=OPTION_NUMBER,
                                  option_kappa=OPTION_KAPPA, seed=1000000+t)
    result = evaluate_focal_options(
        focal_position=FOCAL_POSITION, focal_theta=FOCAL_THETA,
        focal_options=options[0], neighbor_positions=_FAM_POSITIONS[t],
        neighbor_headings=_FAM_HEADINGS[t], neighbor_options=options[1:],
        V=6.0, rep=1.0, division=40, percept_kappa=2.5,
        sample_size=100, TH=30, seed=1234+t)
    return result.selected_heading


def summarize(name, headings, social, kappa, output_dir):
    turns = wrap(headings - FOCAL_THETA)
    means, betas, counts = [], [], []
    for low, high in zip(KAPPA_BINS[:-1], KAPPA_BINS[1:]):
        mask = (kappa >= low) & (kappa < high)
        if not np.any(mask):
            continue
        beta = turning_gain_circularMLE(social[mask], turns[mask])
        means.append(float(kappa[mask].mean()))
        betas.append(float(beta))
        counts.append(int(mask.sum()))
    path = output_dir / f'{name}_single.npz'
    np.savez(path, kappa_mean=np.asarray(means), beta=np.asarray(betas),
             n=np.asarray(counts), kappa_bins=KAPPA_BINS,
             gain_estimator=np.array('circular_MLE'))
    np.savez(output_dir / f'{name}_single_raw.npz', updated_headings=headings,
             actual_turn=turns)
    print(f'\n{name.upper()} (circular MLE) -> {path}')
    print(f'{"Mean kappa":>12} {"N":>8} {"Beta":>10}')
    for k, n, b in zip(means, counts, betas):
        print(f'{k:12.4f} {n:8d} {b:10.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', nargs='+', choices=['spp','boids','fam'], default=['spp','boids','fam'])
    parser.add_argument('--out', type=Path, default=Path('work/single'))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261111)
    parser.add_argument('--reuse-inputs', action='store_true', help='Reuse saved headings and positions')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    shared_path = args.out/'shared_inputs.npz'
    if args.reuse_inputs:
        if not shared_path.exists():
            parser.error(f'Cannot reuse missing {shared_path}')
        with np.load(shared_path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        data = generate_inputs(args.seed)
        np.savez(shared_path, **data)
        print(f'Saved shared inputs: {shared_path}')
    # Validate FAM ring geometry; Boids has its own independent positions.
    positions = np.asarray(data['neighbor_positions'])
    if positions.ndim != 3 or positions.shape[1:] != (N_NEIGHBORS, 2):
        parser.error('Invalid FAM neighbor positions shape')
    if not np.allclose(np.linalg.norm(positions, axis=2), NEIGHBOR_RADIUS, atol=1e-9):
        parser.error('FAM neighbors must lie on the radius-6.25 circle')
    expected_phi = 2*np.pi*np.arange(N_NEIGHBORS)/N_NEIGHBORS
    expected_ring = NEIGHBOR_RADIUS*np.column_stack((np.cos(expected_phi), np.sin(expected_phi)))
    if not np.allclose(positions, expected_ring[None, :, :], atol=1e-9):
        parser.error('Saved FAM geometry is not a regular ring; check --out')
    headings = data['neighbor_headings']
    positions = data['neighbor_positions']
    boid_positions = np.asarray(data['boid_neighbor_positions'])
    if boid_positions.shape != positions.shape:
        parser.error('Boids position shape does not match shared inputs')
    social = data['social_discrepancy']
    kappa = data['kappa_realized']
    n = len(headings)
    print(f'Trials: {n:,}; models: {", ".join(args.models)}')
    print(f'FAM: regular angles, six neighbors on radius-{NEIGHBOR_RADIUS} ring')
    print(f'Boids: six random neighbors in radius-{BOIDS_DISK_RADIUS} disk')
    if 'spp' in args.models:
        # SPP exactly follows the mean social heading.
        updated = np.arctan2(np.sin(headings).mean(axis=1), np.cos(headings).mean(axis=1))
        summarize('spp', updated, social, kappa, args.out)
    if 'boids' in args.models:
        updated = np.array([boid_step(boid_positions[t], headings[t]) for t in range(n)])
        summarize('boid', updated, social, kappa, args.out)
    if 'fam' in args.models:
        start = time.perf_counter()
        if args.workers < 1:
            parser.error('--workers must be >= 1')
        with ProcessPoolExecutor(max_workers=args.workers,
                                 initializer=init_fam_worker,
                                 initargs=(str(shared_path),)) as executor:
            updated = np.fromiter(executor.map(fam_trial, range(n), chunksize=10),
                                  dtype=float, count=n)
        print(f'FAM elapsed: {(time.perf_counter()-start)/60:.1f} min')
        summarize('fam', updated, social, kappa, args.out)
    print('\nDone. All saved beta values use turning_gain_circularMLE().')


if __name__ == '__main__':
    main()
