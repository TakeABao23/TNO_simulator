#!/usr/bin/env python3
"""
Post-hoc plots for a main.py results folder's posteriors.csv:
chain diagnostics (trace, corner, and parameter-vs-likelihood plots, via
chain_plotter.py) plus an end-of-burn-in-vs-last posterior sample
comparison -- each built into a simulated Population and plotted side by
side against the Pluto reference population, so the comparison shows what
sampling itself achieved, without burn-in's own (usually much larger)
movement dominating the picture the way comparing from the pre-burn-in
starting draw would.

Usage:
    python plot_posterior_result.py results/<obj>/<run folder>/posteriors.csv
"""
import argparse
import csv
import os

import commentjson

import chain_plotter
from population_class import Population, build_reference_pop
from population_plotter import plot_sep_vs_dm_comparison, plot_pa_vs_sep_comparison
from TNO_sim_lib import load_det_prob


def load_first_and_last_sample(posteriors_path):
    """
    Read a posteriors.csv and return (first_sample, last_sample), each a
    dict mapping column name to value (the same row twice if there is
    only one). Raises ValueError if it has no samples.
    """
    with open(posteriors_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        first_row = last_row = next(reader, None)
        for last_row in reader:
            pass
    if first_row is None:
        raise ValueError(f"No posterior samples found in {posteriors_path}")

    def to_dict(row):
        return dict(zip(header, (float(v) for v in row)))

    return to_dict(first_row), to_dict(last_row)


def load_burnin_end_sample(results_folder):
    """
    Load walker 0's row from results_folder/burnin_end.csv -- written by
    emcee_walker.emcee_walker() right after burn-in, via
    TNO_sim_lib.save_walker_positions() (see its docstring) -- as a dict
    mapping parameter name to value.

    Used by main() (the standalone CLI path, run after the fact against a
    saved posteriors.csv, with no live sampler to pull
    sampler.burnin_end_params from directly, unlike main.py's
    plot_and_write()).

    Returns None if the file doesn't exist (e.g. a run from before this
    feature existed) -- callers should fall back to posteriors.csv's own
    first row (see plot_first_last_comparison's first_params parameter).
    """
    path = os.path.join(results_folder, "burnin_end.csv")
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        first_row = next(reader)
    return dict(zip(header, (float(v) for v in first_row)))


def load_run_runprops(posteriors_path):
    """
    Load the runprops.txt that sits alongside posteriors.csv (as
    main.py leaves in a run's results folder) -- needed so the
    Population objects built here draw orbital elements using the same
    moon_param_names/orb_param_names/draw-expression definitions the run
    actually used.
    """
    runprops_path = os.path.join(os.path.dirname(posteriors_path), "runprops.txt")
    with open(runprops_path) as f:
        return commentjson.load(f)


def save_plots(dm_fig, pa_fig, results_folder):
    """
    Save the sep-vs-dm and pa-vs-sep comparison figures to results_folder
    as PNGs, alongside the run's other output (posteriors.csv, params.py).

    Returns (dm_path, pa_path).
    """
    dm_path = os.path.join(results_folder, "sep_vs_dm_comparison.png")
    pa_path = os.path.join(results_folder, "pa_vs_sep_comparison.png")
    dm_fig.savefig(dm_path, dpi=150)
    pa_fig.savefig(pa_path, dpi=150)
    return dm_path, pa_path


def plot_first_last_comparison(posteriors_path, reference_pop, run_runprops, det_prob_fn,
                                first_params=None, results_folder=None):
    """
    Build simulated Populations from a "start" and "end" parameter set and
    plot them next to each other (and against `reference_pop`) so what
    sampling itself achieved is easy to see, without burn-in's own
    (usually much larger) movement dominating the comparison the way
    starting from the pre-burn-in draw would.

    `run_runprops` supplies the moon_param_names/orb_param_names/draw
    expressions Population() needs to draw orbital elements -- the same
    runprops the run itself used (see load_run_runprops).

    `first_params`, if given (e.g. main.py's
    sampler.burnin_end_params, or plot_posterior_result.py's own
    load_burnin_end_sample()) -- walker 0's position right at the end of
    burn-in -- is used as the "start" set instead of posteriors_path's
    first row. The first row is only the first post-burn-in *posterior*
    sample (i.e. one MCMC step past end-of-burn-in), not what burn-in
    itself actually left off at -- prefer `first_params` when available.

    `results_folder`, if given, saves the two comparison plots there via
    save_plots() (e.g. the same results folder posteriors.csv came from).

    Returns (first_pop, last_pop).
    """
    csv_first_params, last_params = load_first_and_last_sample(posteriors_path)
    if first_params is not None:
        first_label = "End of burn-in"
    else:
        first_params = csv_first_params
        first_label = "First posterior"

    first_pop = Population(reference_pop.popu, first_params, det_prob_fn, runprops=run_runprops)
    last_pop = Population(reference_pop.popu, last_params, det_prob_fn, runprops=run_runprops)

    named_pops = [(first_label, first_pop), ("Last posterior", last_pop)]
    dm_fig = plot_sep_vs_dm_comparison(named_pops, reference_pop.popu)
    pa_fig = plot_pa_vs_sep_comparison(named_pops, reference_pop.popu)

    if results_folder is not None:
        dm_path, pa_path = save_plots(dm_fig, pa_fig, results_folder)
        print(f"Comparison plots saved to {dm_path} and {pa_path}")

    return first_pop, last_pop


def main(posteriors_path):
    results_folder = os.path.dirname(os.path.abspath(posteriors_path))
    run_runprops = load_run_runprops(posteriors_path)
    # Rebuild the run's reference exactly as emcee_walker() did: its own
    # det_prob, and its csv (load_runprops copies it into the results
    # folder) or its synthetic population regenerated from numpy_seed.
    det_prob_fn = load_det_prob(run_runprops)
    ref_name = run_runprops.get("reference_pop")
    ref_csv = os.path.join(results_folder, str(ref_name))
    if os.path.exists(ref_csv):
        run_runprops["reference_pop_file"] = ref_csv
    reference_pop = build_reference_pop(run_runprops, det_prob_fn)
    print(reference_pop)

    chain_plotter.plot_diagnostics_from_csv(posteriors_path, results_folder=results_folder)
    first_params = load_burnin_end_sample(results_folder)
    first_pop, last_pop = plot_first_last_comparison(
        posteriors_path, reference_pop, run_runprops, det_prob_fn,
        first_params=first_params, results_folder=results_folder)

    print("End of burn-in sample:" if first_params is not None else "First posterior sample:")
    print(first_pop)
    print("Last posterior sample:")
    print(last_pop)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("posteriors_csv",
                         help="Path to a posteriors.csv written by main.py")
    args = parser.parse_args()
    main(args.posteriors_csv)
