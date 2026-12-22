# AROB 2027 FAM reproduction package

This package reproduces Figures 2 and 3 and Table 1 from archived data.
Run commands from the repository root. Paths below use a POSIX shell.
The original figures and fit tables are in `reference/`. Generated files go
to `work/`. Use a fresh working copy for independent runs, since commands
can replace earlier outputs in `work/`.

## 1. From saved data (verified)

Python 3.11.15 was used for verification. Matplotlib must find Arial regular,
bold and italic. Install licensed copies locally if needed. Arial is not
distributed here. No GPU or trajectory download is needed for this section.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/plot_figure2.py
python analysis/plot_figure3.py
python analysis/table1.py work/render > work/table1.csv
cat work/table1.csv
```

Each plot script writes PDF, PNG and a fit CSV in `work/render/`.
To print Table 1 directly from the archived CSVs, run
`python analysis/table1.py` with standard Python alone. The table omits the
polarity regression and rounds R² to three decimals and each difference
to two. The controlled Hill fit has a free upper asymptote.

During packaging, both regenerated PNGs and both CSVs matched the originals
byte for byte. The PDFs matched after excluding CreationDate. The archived
PDFs matched the manuscript PDFs exactly. All 24 reported Table 1 values
matched the manuscript. Fonts and library versions can affect rendering.

## 2. From the archived collective trajectory (optional)

The 213 MB archive is intended for a separate GitHub Release. Place
`PM_trajectory_N300_kper2p5_kop3.npz` in `data/trajectories/`.
Its SHA-256 is
`4f6019ef601abd5e614a687bb9106552f04b44df6e5bd43f1081d2053e27088a`.

```sh
python analysis/300_agent_bayse_stats.py --refresh
python analysis/plot_figure2.py --data work/collective --out work/reanalysis
```

The first command recomputes Delaunay neighborhoods, circular gains,
bootstrap intervals and the two snapshot frames. It can take considerable
time. Combine the resulting Figure 2 fit CSV with the Figure 3 fit CSV in
one directory and pass that directory to table1.py, as below.

## 3. From simulations (unverified)

### Collective FAM

Use a CUDA-capable NVIDIA GPU with a compatible driver and CUDA toolkit.
Install the additional dependencies in the activated environment. The GPU
package pins come from the source project and were not tested here.

```sh
python -m pip install -r simulation/requirements.txt
python simulation/run_collective.py
python analysis/300_agent_bayse_stats.py --refresh --trajectory work/simulation/PM_trajectory_N300_kper2p5_kop3.npz
python analysis/plot_figure2.py --data work/collective --out work/simulated
```

The launcher refuses to overwrite a trajectory. Sections 2 and 3 share
`work/collective/`, so keep separate working copies if comparing them.

### Controlled FAM, SPP and Boid

The controlled comparison runs on CPU. Reuse the exact trial inputs for
the closest comparison. Adjust the worker count to available CPU capacity.

```sh
mkdir -p work/single
cp data/shared_inputs.npz work/single/
python analysis/compare_spp_boids_fam_circular_mle.py --reuse-inputs --workers 8
python analysis/plot_figure3.py --data work/single --out work/simulated
python analysis/table1.py work/simulated > work/simulated/table1.csv
```

The last command requires both simulated figures. To generate new inputs
instead, omit the copy and the reuse flag and specify `--seed 20261111`.
This is the current generator default. The archive does not record that
seed. FAM uses trial-indexed seeds for options and selection.

## Parameter audit and limitations

- The trajectory contains 100,000 frames of 300 agents with V = 6,
  R = 1, 40 sectors, 60 options, perceptual concentration 2.5 and option
  concentration 3. The CUDA update uses turning cost sigma = 1.5.
  The launcher passes the archived settings explicitly because several
  generic engine defaults differ. It uses L = 150, seed 30000000, mu = 0,
  40 boundary steps and float32 positions saved after each update.
- The historical trajectory launcher and exact engine revision could not
  be established. The boundary mode is absent from the metadata. The new
  launcher assumes the current open mode. The current engine initializes
  nonzero-index options with concentration 0 and uses 3 on subsequent
  updates. The manuscript describes concentration 3 without a first-step
  exception. Exact trajectory replay is uncertain.
- **Unresolved enumeration threshold.** The manuscript specifies fewer
  than 40 combinations. The archive records TH = 30 and both engines
  enumerate up to and including 30, then sample 100 with replacement.
  Cases 31 through 39 differ. The implementation is unchanged.
- Collective data were sampled every ten steps. Of 3,000,000 observations,
  2,284,373 met the absolute 5–60 degree criterion. Ten polarity bins,
  500 moving-block replicates, 100 sampled frames per block (1,000 steps)
  and seed 42 agree with the saved summary. Mean neighbor count was
  5.798721. The source neighborhood report gives a median mean distance
  of 6.25548 for six neighbors, reported as 6.26. The ring uses 6.25.
- The author confirmed six neighbors. The working source had been left
  at ten after another test. The public comparison uses six, matching
  the archived arrays. The 43,200 trials cover six target directions
  (10–60 degrees in steps of 10), nine concentrations (0.1, 0.2, 0.5,
  1, 2, 3, 5, 10, 20) and 800 repeats per pair. Models share headings.
  FAM uses a regular ring and Boid uses a disk with zone boundaries
  1, 6.7205358 (reported as 6.72) and 10. The controlled fit uses eight
  bins with mean realized concentration at most 15.
- Both fits use unweighted bin means. Information criteria count residual
  variance. Figure 2 omits the common Gaussian constant and Figure 3
  includes it. Differences are calculated within each experiment.

## File guide and provenance

- `simulation/fma_simulation.py` contains the CUDA engine. `movement.py`
  computes candidate positions and `heterogeneity.py` constructs sector
  boundaries. `run_collective.py` is the new metadata-based launcher.
- `analysis/` contains the paper scripts from FAM-inference's
  `analysis/AROB_inference/`. The collective statistics and controlled
  comparison scripts above use `utils.py` for circular MLE.
  `fam_single_agent_cpu.py` evaluates focal FAM options.
  `fits.py` extracts the required functions from `plot_arob_figures.py`
  and `plot_three_models_fam_fit_sensitivity.py`. The figure scripts share
  `paper_panels.py` and `paper.mplstyle`. `table1.py` is a new CSV formatter.
- `data/fit_results.npz` and `sample_summary.csv` come from
  `results/bayesian_fit_stats/`. `snapshot.npz` contains only zero-based
  position frames 35000 and 35001 extracted from the trajectory.
- `data/shared_inputs.npz` stores directions, positions and concentrations.
  `fam_single.npz`, `spp_single.npz` and `boid_single.npz` store binned
  responses and counts. These files and the six files in `reference/`
  come from the paper scripts' original results directory.
- The root requirements cover analysis and plotting. The simulation
  requirements extend them. The original MIT license is included.
