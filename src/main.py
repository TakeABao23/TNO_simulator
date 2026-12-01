#!/usr/bin/env python3
"""
Run the emcee population fit for one runs/<objectname>/<run_file>
directory, then write its posteriors, diagnostic plots and
next_runprops.txt into a new results/ folder.

Usage (MPIPool needs at least 2 processes):
    mpiexec -n <numprocs> python src/main.py runs/Example/000

`run_dir` may be given relative to the current directory or to the
project root (the folder holding runs/, results/, data/ and src/).
"""
import argparse
import os

import numpy as np

import chain_plotter
import plot_posterior_result
import runprops

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def plot_and_write(sampler, run_config, results_folder):
    # moon_param_names now lives in runprops itself (run_config), not a
    # module-level constant -- there's no more params.py/param_versions.py
    # to have swapped it out from under us.
    param_names = run_config.get("moon_param_names")
    # sampler.burnin_steps (see emcee_walker.emcee_walker()) is how many
    # leading steps are burn-in -- the sampler is no longer reset() after
    # burn-in (so chain_plotter.plot_trace_full() can still see it), so
    # posteriors.csv has to discard those steps explicitly here instead.
    burnin_steps = getattr(sampler, "burnin_steps", 0)
    chain = sampler.get_chain(discard=burnin_steps)  # (nsteps, nwalkers, ndim), post-burn-in only
    nsteps, nwalkers, _ = chain.shape
    samples = chain.reshape(-1, chain.shape[-1])  # matches get_chain(flat=True)
    # One row per (step, walker); step varies slowest, matching the
    # chain's own flatten order, so this lines up with `samples`.
    step_numbers = np.repeat(np.arange(nsteps), nwalkers)
    ll_counts = np.asarray(sampler.get_blobs(discard=burnin_steps, flat=True), dtype=float)

    extra_columns = ["step", "ll_count"]
    header = ",".join(extra_columns + list(param_names)) if param_names else ",".join(extra_columns)
    posteriors_path = os.path.join(results_folder, "posteriors.csv")
    runprops.ensure_results_folder(results_folder)
    full_data = np.column_stack([step_numbers, ll_counts, samples])
    # column_stack upcasts step_numbers to float alongside the other
    # columns, so it needs its own integer format to write back out as
    # an int rather than e.g. "0.000000000000000000e+00".
    fmt = ["%d"] + ["%.18e"] * (full_data.shape[1] - 1)
    np.savetxt(posteriors_path, full_data, delimiter=",", header=header, comments="", fmt=fmt)
    print(f"Posterior samples written to {posteriors_path}")

    # Trace/corner/parameter-vs-likelihood diagnostic plots of the chain,
    # straight off the live sampler (so they use the full log-posterior,
    # not just the ll_count blob posteriors.csv records).
    if param_names:
        chain_plotter.plot_diagnostics_from_sampler(sampler, param_names, results_folder=results_folder)

    # Compare where burn-in left off against the chain's last posterior
    # sample, rather than only ever looking at the last one -- shows what
    # sampling itself achieved, without burn-in's own (usually much larger)
    # movement dominating the comparison.
    plot_posterior_result.plot_first_last_comparison(
        posteriors_path, sampler.reference_pop, run_config, sampler.det_prob_fn,
        first_params=sampler.burnin_end_params, results_folder=results_folder
    )

    if param_names:
        log_probs = sampler.get_log_prob(discard=burnin_steps, flat=True)
        best_sample = samples[np.argmax(log_probs)]
        runprops.ensure_results_folder(results_folder)
        try:
            next_runprops_path = runprops.write_next_runprops(
                best_sample, param_names, run_config, results_folder
            )
            print(f"Next-run runprops written to {next_runprops_path}")
        except (OSError, ValueError) as exc:
            print(f"Could not write a next-run runprops: {exc}")

    return results_folder


EXAMPLE_RUN_DIR = os.path.join("runs", "Example", "000")


def _ask_on_driver(prompt):
    """
    input() on the MPI driver rank only, with the answer broadcast to
    every rank -- only rank 0 has stdin under mpiexec, so prompting on
    every rank would hang the workers.
    """
    answer = input(prompt) if runprops.is_mpi_driver() else None
    try:
        from mpi4py import MPI
    except ImportError:
        return answer
    return MPI.COMM_WORLD.bcast(answer, root=0)


def _resolve_run_dir(run_dir):
    """
    Absolute path of `run_dir`: as given if it exists relative to the
    current directory, otherwise relative to PROJECT_DIR.
    """
    if os.path.isdir(run_dir):
        return os.path.abspath(run_dir)
    return os.path.join(PROJECT_DIR, run_dir)


def run(run_dir):
    """
    Run emcee_walker.emcee_walker() against the runprops.txt in `run_dir`.

    `run_dir` is a runs/<objectname>/<run_file> directory (see
    _resolve_run_dir()). If it has no runprops.txt, offers to run the
    example in EXAMPLE_RUN_DIR instead.

    Returns (results_folder, sampler, run_config) on the MPI driver rank,
    or (None, None, None) on worker ranks. plot_and_write() then writes
    posteriors.csv, the diagnostic plots (see chain_plotter.py), the
    first-vs-last comparison plots, and next_runprops.txt.
    """
    run_dir_abs = _resolve_run_dir(run_dir)
    if not os.path.exists(os.path.join(run_dir_abs, "runprops.txt")):
        if runprops.is_mpi_driver():
            print(f"No runprops.txt found in {run_dir_abs} -- expected a "
                  "runs/<objectname>/<run_file> directory.")
        response = _ask_on_driver(
            f"Run the example in {EXAMPLE_RUN_DIR} instead? Y/N: ")
        if response.strip().lower() != "y":
            raise FileNotFoundError(
                f"No runprops.txt found in {run_dir_abs}, no example "
                "loaded. Exiting.")
        run_dir = EXAMPLE_RUN_DIR
        run_dir_abs = _resolve_run_dir(run_dir)

    import emcee_walker
    run_config = runprops.load_runprops(
        run_dir_abs, make_results_folder=runprops.is_mpi_driver())
    if run_config is None:
        raise ValueError(
            f"{run_dir_abs} is not a runs/<objectname>/<run_file> (or "
            "results/...) directory, so load_runprops() can't use it.")

    results_folder = run_config.get("results_folder")
    if results_folder:
        runprops.mark_running(results_folder, run_dir)
    try:
        sampler = emcee_walker.emcee_walker(run_config)
    except BaseException:
        if results_folder:
            runprops.mark_crashed(results_folder)
        raise

    if not results_folder:
        return None, None, None  # MPI worker rank: the driver reports
    print(f"Run complete. Results in {results_folder}")
    return results_folder, sampler, run_config


def main(run_dir):
    results_folder, sampler, run_config = run(run_dir)
    if sampler is not None:
        try:
            plot_and_write(sampler, run_config, results_folder)
        except BaseException:
            runprops.mark_crashed(results_folder)
            raise
        runprops.mark_finished(results_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir",
                         help="runs/<objectname>/<run_file> directory")
    args = parser.parse_args()
    main(args.run_dir)
