"""
Plot position angle vs. separation for an observed TNB catalog.

Same polar layout as population_plotter.plot_pa_vs_sep (PA measured
from north, increasing clockwise as drawn; radius = separation in
arcsec; color = delta magnitude), but for a catalog csv in data/.

Usage (from TNO_simulator/ or src/):
    python src/plot_catalog_pa_sep.py
    python src/plot_catalog_pa_sep.py data/tnbs_first_detections_hst.csv
    python src/plot_catalog_pa_sep.py --log --show

Figures are saved to results/reference_plots/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = PROJECT_ROOT / "data" / "tnbs_first_detections_hst.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "reference_plots"


def resolve_catalog(path):
    """Find `path` relative to the cwd, the project root, or data/."""
    path = Path(path)
    for cand in (path, PROJECT_ROOT / path, PROJECT_ROOT / "data" / path):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Catalog not found: {path}")


def plot_catalog_pa_vs_sep(observed, title=None, log_r=False):
    """
    Plot position angle vs. separation on a polar projection, colored
    by delta magnitude.

    Parameters
    ----------
    observed : pd.DataFrame
        Catalog with columns pa (deg), sep (arcsec), dm (mag).
    title : str, optional
        Plot title.
    log_r : bool
        Use a log radial axis (useful since sep spans decades).

    Returns
    -------
    fig, ax
    """
    binaries = observed.dropna(subset=["pa", "sep", "dm"])
    theta = np.radians(binaries["pa"])
    r = binaries["sep"]

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    if log_r:
        ax.set_rscale("symlog", linthresh=r.min())

    sc = ax.scatter(theta, r, c=binaries["dm"], cmap="viridis",
                    s=80, marker="*", edgecolors="k", linewidths=0.5,
                    zorder=5)

    fig.colorbar(sc, ax=ax, label=r"$\Delta m$ (mag)", pad=0.1)
    ax.set_title(title or "Position Angle vs. Separation (arcsec)")
    plt.tight_layout()
    return fig, ax


def main():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("catalog", nargs="?", default=str(DEFAULT_CATALOG),
                        help="catalog csv (default: %(default)s)")
    parser.add_argument("--save", metavar="FILE",
                        help="output filename; a bare name goes in "
                             "results/reference_plots/ (default: "
                             "<catalog>_pa_sep[_log].png)")
    parser.add_argument("--show", action="store_true",
                        help="also open the figure in a window")
    parser.add_argument("--log", action="store_true",
                        help="log-scaled radial (separation) axis")
    args = parser.parse_args()

    path = resolve_catalog(args.catalog)
    observed = pd.read_csv(path)
    n = observed.dropna(subset=["pa", "sep", "dm"]).shape[0]
    title = f"{path.stem}  (N = {n})"
    fig, _ = plot_catalog_pa_vs_sep(observed, title=title, log_r=args.log)

    suffix = "_pa_sep_log.png" if args.log else "_pa_sep.png"
    out = Path(args.save or path.stem + suffix)
    if out.parent == Path("."):
        out = OUTPUT_DIR / out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved {out}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
