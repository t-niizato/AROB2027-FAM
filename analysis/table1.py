"""Print Table 1 as CSV using the published precision."""
import argparse
import csv
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?",
                        default=Path(__file__).resolve().parents[1] / "reference")
    directory = parser.parse_args().directory
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["experiment", "n_bins", "model", "R2", "delta_AIC",
                     "delta_AICc", "delta_BIC"])
    for number, experiment in [(2, "Collective"), (3, "Controlled")]:
        with (directory / f"figure{number}_fits.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                if row["model"] == "Linear":
                    continue
                writer.writerow([experiment, row["n_bins"], row["model"].split(" (")[0],
                                 format(float(row["R2"]), ".3f"),
                                 *(format(float(row["delta_" + key]), ".2f")
                                   for key in ("AIC", "AICc", "BIC"))])


if __name__ == "__main__":
    main()
