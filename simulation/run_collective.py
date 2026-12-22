"""Run the current CUDA implementation with the archived trajectory settings."""
from pathlib import Path
import numpy as np
from fma_simulation import init_swarm_state, run_and_record_profile


def main():
    path = Path("work/simulation/PM_trajectory_N300_kper2p5_kop3.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    # The archive records boundary_steps but no mode. Use the engine default.
    settings = dict(N=300, L=150.0, R=1.0, division=40, option_number=60,
                    V=6.0, kappa=2.5, mu=0.0, option_kappa=3.0, seed=30000000,
                    boundary="open", boundary_steps=40)
    state, buffers = init_swarm_state(**settings)
    run = dict(T=100000, record_every=1, sample_size=100, TH=30)
    positions, _, _ = run_and_record_profile(state, buffers, **run)
    settings["percept_kappa"] = settings.pop("kappa")
    run["save_every"] = run.pop("record_every")
    with path.open("xb") as f:
        np.savez_compressed(f, pos=positions.astype(np.float32), rep=0,
                            pos_dtype="float32", **settings, **run)
    print(path)


if __name__ == "__main__":
    main()
