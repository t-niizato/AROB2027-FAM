"""
Single-agent CPU port of the focal FAM decision logic.

Purpose
-------
Reproduce the option-evaluation / option-selection logic of the CUDA model
for one focal individual and a small fixed neighborhood, without CUDA.

This file intentionally does NOT simulate a whole swarm.  It is designed for
controlled one-step experiments such as:

    social precision -> option landscape -> selected turn -> turning gain

The CUDA source logic ported here is:

1. For every focal candidate option:
   - compute the focal candidate next position
   - define radius as the maximum CURRENT focal-neighbor distance
   - for every neighbor, generate its candidate next positions
   - candidates with distance < rep are used to construct a repulsion mask
   - candidates with rep < distance < radius are admissible future candidates
   - combine one admissible candidate from each active neighbor
   - convert the resulting relative directions into a perceptual bit pattern
   - remove sectors blocked by the repulsion mask
   - count unique non-zero bit patterns (U / opt_count)
   - use the sum of popcounts across unique patterns as the tie-break score

2. Choose the focal option with:
       max opt_count
   then:
       max pop_sum
   then:
       random tie break

The original CUDA implementation samples at most sample_size=100 combinations
when the full Cartesian product is larger than TH.  This CPU version preserves
that logic.
"""

from __future__ import annotations

import math
from itertools import product
from dataclasses import dataclass
from typing import Optional

import numpy as np


# ============================================================
# Helpers
# ============================================================

def wrap_pi(x):
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(x) + np.pi) % (2.0 * np.pi) - np.pi


def circular_mean_and_r(theta):
    """Circular mean and resultant length."""
    theta = np.asarray(theta, dtype=float)
    z = np.mean(np.exp(1j * theta))
    return float(np.angle(z)), float(np.abs(z))


def candidate_positions(position, theta, options, V):
    """
    Candidate next positions.

    Parameters
    ----------
    position : (2,) array
    theta    : scalar current heading
    options  : (K,) relative turn angles
    V        : step length used for candidate prediction

    Returns
    -------
    xy : (K, 2)
    """
    heading = theta + np.asarray(options, dtype=float)

    x = position[0] + V * np.cos(heading)
    y = position[1] + V * np.sin(heading)

    return np.column_stack([x, y])


def vonmises_hetero_angles(num_sections, kappa=1.0, mu=0.0):
    """
    Exact CPU reproduction of heterogeneity.vonmises_hetero_angles():

        theta = linspace(-pi, pi, num_sections + 1)
        cdf   = vonmises.cdf(theta, kappa, loc=mu)
        edges = -pi + 2*pi*cdf
    """
    from scipy.stats import vonmises

    theta = np.linspace(
        -np.pi,
        np.pi,
        int(num_sections) + 1,
    )

    cdf = vonmises.cdf(
        theta,
        kappa,
        loc=mu,
    )

    return (
        -np.pi
        + 2.0 * np.pi * cdf
    )


def bin_search_edges(edges, angle):
    """Equivalent to searchsorted(edges, angle, side='right') - 1."""
    idx = np.searchsorted(
        edges,
        angle,
        side="right",
    ) - 1

    return int(
        np.clip(
            idx,
            0,
            len(edges) - 2,
        )
    )


def popcount_int(x):
    return int(int(x).bit_count())


# ============================================================
# Result container
# ============================================================

@dataclass
class FocalDecisionResult:
    focal_options: np.ndarray
    opt_count: np.ndarray
    pop_sum: np.ndarray
    selected_index: int
    selected_option: float
    selected_heading: float

    # Useful mechanistic diagnostics
    product_size: np.ndarray
    sampled_patterns: np.ndarray
    unique_patterns: np.ndarray

    # Optional entropy of the sampled perceptual-state distribution
    entropy: np.ndarray


# ============================================================
# Core perceptual-state construction
# ============================================================

def _repulsion_mask_for_neighbor(
    neighbor_candidates,
    target_xy,
    rep2,
    base_theta,
    edges,
):
    """
    Port of _update_rep_mask_for_neighbor().

    Neighbor candidate positions closer than rep to the focal candidate
    contribute occupied sectors to the repulsion mask.
    """
    rep_mask = 0

    diff = neighbor_candidates - target_xy[None, :]
    d2 = np.sum(diff * diff, axis=1)

    close_idx = np.where(d2 < rep2)[0]

    for c in close_idx:
        dx, dy = diff[c]

        ang = math.atan2(dy, dx)

        # CUDA source:
        # d = wrap_pi(ang - base_theta - pi)
        rel = float(
            wrap_pi(
                ang - base_theta - np.pi
            )
        )

        sector = bin_search_edges(
            edges,
            rel,
        )

        rep_mask |= (1 << sector)

    return rep_mask


def _valid_neighbor_columns(
    neighbor_candidates,
    target_xy,
    rep2,
    radius2,
):
    """
    Columns satisfying:
        rep^2 < distance^2 < radius^2
    """
    diff = neighbor_candidates - target_xy[None, :]
    d2 = np.sum(diff * diff, axis=1)

    return np.where(
        (d2 < radius2)
        & (d2 > rep2)
    )[0]


def _pattern_from_choice(
    active_neighbors,
    valid_columns,
    neighbor_candidate_xy,
    target_xy,
    base_theta,
    edges,
    keep_mask,
    chosen_local_indices,
):
    """
    Build one perceptual bit pattern from one Cartesian-product choice.
    """
    bits = 0

    for local_g, neigh in enumerate(active_neighbors):

        cols = valid_columns[local_g]

        local_choice = int(
            chosen_local_indices[local_g]
        )

        col = int(
            cols[local_choice]
        )

        point = neighbor_candidate_xy[
            neigh,
            col,
        ]

        dx = point[0] - target_xy[0]
        dy = point[1] - target_xy[1]

        ang = (
            math.atan2(dy, dx)
            - base_theta
            - np.pi
        )

        rel = float(wrap_pi(ang))

        sector = bin_search_edges(
            edges,
            rel,
        )

        bits |= (1 << sector)

    bits &= keep_mask

    return bits


def _summarize_patterns(patterns):
    """
    Reproduce:
        opt_count = number of unique non-zero perceptual bit patterns
        pop_sum   = sum(popcount(pattern)) across unique patterns

    Also return entropy of the sampled non-zero pattern frequencies.
    """
    patterns = np.asarray(
        patterns,
        dtype=np.int64,
    )

    patterns = patterns[
        patterns != 0
    ]

    if len(patterns) == 0:
        return 0, 0, 0.0, 0

    uniq, counts = np.unique(
        patterns,
        return_counts=True,
    )

    opt_count = len(uniq)

    pop_sum = int(
        np.sum(
            [
                popcount_int(x)
                for x in uniq
            ]
        )
    )

    p = counts / counts.sum()

    entropy = float(
        -np.sum(
            p * np.log(p)
        )
    )

    return (
        int(opt_count),
        pop_sum,
        entropy,
        int(len(uniq)),
    )


# ============================================================
# One focal option
# ============================================================

def evaluate_one_focal_option(
    focal_option,
    focal_position,
    focal_theta,
    focal_radius2,
    neighbor_options,
    neighbor_candidate_xy,
    rep,
    V,
    edges,
    sample_size,
    TH,
    rng,
):
    """
    CPU port of one (focal individual, focal option) evaluation.
    """
    rep2 = rep * rep

    focal_heading_candidate = (
        focal_theta + focal_option
    )

    target_xy = np.array(
        [
            focal_position[0]
            + V * math.cos(focal_heading_candidate),

            focal_position[1]
            + V * math.sin(focal_heading_candidate),
        ],
        dtype=float,
    )

    base_theta = focal_heading_candidate

    division = len(edges) - 1

    if division > 63:
        raise ValueError(
            "division must be <= 63 "
            "to reproduce the int64 bit-mask logic."
        )

    mask_all = (
        (1 << division) - 1
    )

    # --------------------------------------------------------
    # 1. Repulsion mask + valid future options for each neighbor
    # --------------------------------------------------------

    rep_mask = 0

    active_neighbors = []
    valid_columns = []

    n_neighbors = neighbor_candidate_xy.shape[0]

    for neigh in range(n_neighbors):

        cand = neighbor_candidate_xy[
            neigh
        ]

        rep_mask |= _repulsion_mask_for_neighbor(
            neighbor_candidates=cand,
            target_xy=target_xy,
            rep2=rep2,
            base_theta=base_theta,
            edges=edges,
        )

        cols = _valid_neighbor_columns(
            neighbor_candidates=cand,
            target_xy=target_xy,
            rep2=rep2,
            radius2=focal_radius2,
        )

        if len(cols) > 0:
            active_neighbors.append(neigh)
            valid_columns.append(cols)

    if len(active_neighbors) == 0:
        return {
            "opt_count": 0,
            "pop_sum": 0,
            "entropy": 0.0,
            "product_size": 0,
            "n_sampled": 0,
            "n_unique": 0,
        }

    keep_mask = (
        (~rep_mask)
        & mask_all
    )

    widths = np.array(
        [
            len(cols)
            for cols in valid_columns
        ],
        dtype=int,
    )

    product_size = int(
        np.prod(
            widths,
            dtype=np.int64,
        )
    )

    # --------------------------------------------------------
    # 2. Exact enumeration if Cartesian product <= TH
    # --------------------------------------------------------

    patterns = []

    if product_size <= TH:

        ranges = [
            range(w)
            for w in widths
        ]

        for choice in product(
            *ranges
        ):
            bits = _pattern_from_choice(
                active_neighbors=active_neighbors,
                valid_columns=valid_columns,
                neighbor_candidate_xy=neighbor_candidate_xy,
                target_xy=target_xy,
                base_theta=base_theta,
                edges=edges,
                keep_mask=keep_mask,
                chosen_local_indices=choice,
            )

            if bits != 0:
                patterns.append(bits)

    # --------------------------------------------------------
    # 3. Otherwise sample WITH replacement, as CUDA version
    # --------------------------------------------------------

    else:

        nsamp = min(
            int(sample_size),
            100,
        )

        for _ in range(nsamp):

            choice = [
                int(
                    rng.integers(
                        0,
                        w,
                    )
                )
                for w in widths
            ]

            bits = _pattern_from_choice(
                active_neighbors=active_neighbors,
                valid_columns=valid_columns,
                neighbor_candidate_xy=neighbor_candidate_xy,
                target_xy=target_xy,
                base_theta=base_theta,
                edges=edges,
                keep_mask=keep_mask,
                chosen_local_indices=choice,
            )

            patterns.append(bits)

    (
        opt_count,
        pop_sum,
        entropy,
        n_unique,
    ) = _summarize_patterns(
        patterns
    )

    return {
        "opt_count": opt_count,
        "pop_sum": pop_sum,
        "entropy": entropy,
        "product_size": product_size,
        "n_sampled": len(patterns),
        "n_unique": n_unique,
    }


# ============================================================
# Complete focal decision
# ============================================================

def evaluate_focal_options(
    focal_position,
    focal_theta,
    focal_options,
    neighbor_positions,
    neighbor_headings,
    neighbor_options,
    *,
    V=6.0,
    rep=1.0,
    division=40,
    percept_kappa=2.5,
    percept_mu=0.0,
    percept_edges=None,
    sample_size=100,
    TH=30,
    seed=0,
):
    """
    Evaluate and select the focal individual's next turn.

    Parameters
    ----------
    focal_position : (2,)
        Current focal position.

    focal_theta : float
        Current focal heading [rad].

    focal_options : (Kf,)
        Candidate RELATIVE turn angles [rad].
        For fidelity with the swarm model, include 0 as one option.

    neighbor_positions : (M,2)
        Current positions of the M fixed neighbors.

    neighbor_headings : (M,)
        Current headings of the neighbors [rad].

    neighbor_options : (M,Kn) or (Kn,)
        Candidate RELATIVE turn angles for neighbors.
        A one-dimensional array is reused for every neighbor.

    V : float
        Candidate-prediction step length.

    rep : float
        Repulsion threshold.

    percept_edges : (division+1,), optional
        Exact perceptual-sector edges. If omitted, edges are generated
        with the same von Mises-CDF transform as heterogeneity.py.

    percept_kappa : float
        Kappa used to generate heterogeneous perceptual sectors.

    percept_mu : float
        Mu used to generate heterogeneous perceptual sectors.

    Returns
    -------
    FocalDecisionResult
    """
    rng = np.random.default_rng(
        seed
    )

    focal_position = np.asarray(
        focal_position,
        dtype=float,
    )

    neighbor_positions = np.asarray(
        neighbor_positions,
        dtype=float,
    )

    neighbor_headings = np.asarray(
        neighbor_headings,
        dtype=float,
    )

    focal_options = np.asarray(
        focal_options,
        dtype=float,
    )

    M = len(neighbor_positions)

    if neighbor_options is None:
        raise ValueError(
            "neighbor_options must be supplied."
        )

    neighbor_options = np.asarray(
        neighbor_options,
        dtype=float,
    )

    if neighbor_options.ndim == 1:
        neighbor_options = np.tile(
            neighbor_options[None, :],
            (M, 1),
        )

    if neighbor_options.shape[0] != M:
        raise ValueError(
            "neighbor_options must have "
            "one row per neighbor."
        )

    if percept_edges is None:
        percept_edges = vonmises_hetero_angles(
            num_sections=division,
            kappa=percept_kappa,
            mu=percept_mu,
        )

    percept_edges = np.asarray(
        percept_edges,
        dtype=float,
    )

    # --------------------------------------------------------
    # Original radius rule:
    #
    # radius = max current distance to focal Delaunay neighbors
    # --------------------------------------------------------

    current_diff = (
        neighbor_positions
        - focal_position[None, :]
    )

    current_d2 = np.sum(
        current_diff * current_diff,
        axis=1,
    )

    if M == 0:
        focal_radius2 = (
            V * 20.0
        ) ** 2
    else:
        focal_radius2 = float(
            np.max(
                current_d2
            )
        )

    # --------------------------------------------------------
    # Neighbor candidate next positions
    # --------------------------------------------------------

    Kn = neighbor_options.shape[1]

    neighbor_candidate_xy = np.empty(
        (M, Kn, 2),
        dtype=float,
    )

    for j in range(M):

        neighbor_candidate_xy[j] = (
            candidate_positions(
                position=neighbor_positions[j],
                theta=neighbor_headings[j],
                options=neighbor_options[j],
                V=V,
            )
        )

    # --------------------------------------------------------
    # Evaluate every focal option
    # --------------------------------------------------------

    Kf = len(focal_options)

    opt_count = np.zeros(
        Kf,
        dtype=int,
    )

    pop_sum = np.zeros(
        Kf,
        dtype=int,
    )

    entropy = np.zeros(
        Kf,
        dtype=float,
    )

    product_size = np.zeros(
        Kf,
        dtype=np.int64,
    )

    sampled_patterns = np.zeros(
        Kf,
        dtype=int,
    )

    unique_patterns = np.zeros(
        Kf,
        dtype=int,
    )

    for k, focal_option in enumerate(
        focal_options
    ):

        out = evaluate_one_focal_option(
            focal_option=float(focal_option),
            focal_position=focal_position,
            focal_theta=float(focal_theta),
            focal_radius2=focal_radius2,
            neighbor_options=neighbor_options,
            neighbor_candidate_xy=neighbor_candidate_xy,
            rep=float(rep),
            V=float(V),
            edges=percept_edges,
            sample_size=int(sample_size),
            TH=int(TH),
            rng=rng,
        )

        opt_count[k] = out[
            "opt_count"
        ]

        pop_sum[k] = out[
            "pop_sum"
        ]

        entropy[k] = out[
            "entropy"
        ]

        product_size[k] = out[
            "product_size"
        ]

        sampled_patterns[k] = out[
            "n_sampled"
        ]

        unique_patterns[k] = out[
            "n_unique"
        ]

    # --------------------------------------------------------
    # Selection rule:
    #
    # 1. maximum opt_count
    # 2. maximum pop_sum
    # 3. random among exact ties
    # --------------------------------------------------------

    best_opt = np.max(
        opt_count
    )

    candidates = np.where(
        opt_count == best_opt
    )[0]

    best_pop = np.max(
        pop_sum[candidates]
    )

    ties = candidates[
        pop_sum[candidates]
        == best_pop
    ]

    selected_index = int(
        rng.choice(
            ties
        )
    )

    selected_option = float(
        focal_options[
            selected_index
        ]
    )

    selected_heading = float(
        wrap_pi(
            focal_theta
            + selected_option
        )
    )

    return FocalDecisionResult(
        focal_options=focal_options.copy(),
        opt_count=opt_count,
        pop_sum=pop_sum,
        selected_index=selected_index,
        selected_option=selected_option,
        selected_heading=selected_heading,
        product_size=product_size,
        sampled_patterns=sampled_patterns,
        unique_patterns=unique_patterns,
        entropy=entropy,
    )


# ============================================================
# Convenience generator for controlled single-agent experiments
# ============================================================

def make_random_options(
    n_agents,
    option_number=60,
    option_kappa=3.0,
    seed=0,
):
    """
    Generate options in the same basic form as the swarm initializer:
        option 0 = 0
        remaining options ~ von Mises(0, option_kappa)
    """
    rng = np.random.default_rng(
        seed
    )

    options = np.zeros(
        (n_agents, option_number),
        dtype=float,
    )

    options[:, 1:] = rng.vonmises(
        mu=0.0,
        kappa=option_kappa,
        size=(
            n_agents,
            option_number - 1,
        ),
    )

    return options


# ============================================================
# Minimal smoke test
# ============================================================

