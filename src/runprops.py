import commentjson as json
import json as stdjson
import os
import re
import datetime
import shutil
import socket
import traceback
import numpy as np


# Original runprops.txt text per results folder, kept in memory (on the
# process that created the folder) so ensure_results_folder() can restore
# the folder's copy if the folder is deleted mid-run -- not stored in the
# runprops dict itself, which is pickled into every emcee task.
_RUNPROPS_TEXT = {}

RUNNING_MARKER = "RUNNING"
CRASHED_MARKER = "CRASHED"


def _synthetic_reference_names():
    """Names of population_class.SYNTHETIC_REFERENCES (imported lazily)."""
    from population_class import SYNTHETIC_REFERENCES
    return SYNTHETIC_REFERENCES


def set_runprops_value(text, key, value):
    """
    Return `text` (a runprops.txt's contents) with `key`'s value replaced
    by `value`, leaving every other line -- comments included -- as is.
    Returns None if `key` isn't in `text`.
    """
    match = re.search(r'^\s*"%s"\s*:\s*' % re.escape(key), text, re.M)
    if match is None:
        return None
    _, value_end = stdjson.JSONDecoder().raw_decode(text, match.end())
    return text[:match.end()] + stdjson.dumps(value) + text[value_end:]


def load_runprops(run_dir=".", filename="runprops.txt",
                  make_results_folder=False):
    """
    Load runprops.txt from `run_dir`, and optionally set up a results
    folder for this run.

    Only a real run should pass make_results_folder=True (and, under MPI,
    only its driver rank): every call that creates one leaves a new
    timestamped folder behind, which used to make results/ fill up with
    near-empty folders from tests, checks, and worker ranks -- easy to
    mistake for junk and delete out from under a live run. With the
    default False, results_folder is None and nothing is written to disk.

    `run_dir` must be a runs/<objectname>/<run_file> directory (a fresh run)
    or a results/[debug/]<objectname>/<run> directory (resuming). Every
    path this stores in the returned dict (results_folder, runs_file,
    reference_pop_file, chain_file) is absolute, and the caller's working
    directory is never touched -- this is safe to call from a notebook whose
    cwd is the TNO_simulator directory itself, by passing a relative
    `run_dir` such as "runs/Pluto_test/000".

    Returns the runprops dict, or None if `run_dir` doesn't match that
    runs/... or results/... layout, or doesn't contain `filename`. Callers
    that want to support running without a runprops.txt (e.g. a notebook
    with its own hardcoded defaults) should treat a None return as "fall
    back to hardcoded config" rather than an error.
    """
    run_dir = os.path.abspath(run_dir)
    filepath = os.path.join(run_dir, filename)
    parts = run_dir.rstrip(os.sep).split(os.sep)
    # runs/<obj>/<run>, results/<obj>/<run>, or results/debug/<obj>/<run>
    if len(parts) >= 4 and parts[-4] == "results" and parts[-3] == "debug":
        depth = 4
    else:
        depth = 3
    kind = parts[-depth] if len(parts) >= depth else None

    if kind not in ("runs", "results") or not os.path.exists(filepath):
        return None

    print("Read the runprops.txt file")
    with open(filepath) as f:
        runprops = json.load(f)
    runprops['chain_file'] = None
    runprops['runs_file'] = run_dir

    objname = runprops.get("objectname")
    sim_root = os.sep.join(parts[:-depth]) or os.sep

    try:
        import git
        repo = git.Repo(run_dir, search_parent_directories=True)
        sha = repo.head.object.hexsha
    except Exception:
        sha = "N/A (not a git repository)"
    runprops['TNO_simulator commit hash'] = sha

    x = datetime.datetime.now()
    date = x.strftime("%Y-%m-%d_%H.%M.%S")
    runprops["date"] = date
    runprops["time"] = x.strftime("%H:%M:%S")
    run_name = objname + "_" + date + "_" + str(runprops.get("run_file"))
    if runprops['run_file'] == 'debug':
        newpath = os.path.join(sim_root, "results", "debug", objname,
                               run_name)
    else:
        newpath = os.path.join(sim_root, "results", objname, run_name)
    runprops['results_folder'] = newpath if make_results_folder else None

    seed_chosen_here = not isinstance(runprops.get('numpy_seed'), int)
    if seed_chosen_here:
        # OS entropy, not the clock (microsecond * second was 0 whenever
        # second == 0).
        runprops['numpy_seed'] = int(
            np.random.SeedSequence().entropy % 2**32)
    np.random.seed(seed=runprops['numpy_seed'])

    # Resolve input files against the run directory whether or not a
    # results folder is made, so callers that don't make one (notebooks,
    # tests) still find them.
    ref_pop = runprops.get('reference_pop')
    ref_pop_path = None
    if ref_pop and ref_pop not in _synthetic_reference_names():
        candidate = os.path.join(run_dir, ref_pop)
        if os.path.exists(candidate):
            ref_pop_path = candidate
            runprops['reference_pop_file'] = candidate
    run_chain = os.path.join(run_dir, 'chain.h5')
    if kind == "results" and os.path.exists(run_chain):
        runprops['chain_file'] = run_chain

    if not make_results_folder:
        return runprops

    os.makedirs(newpath, exist_ok=True)
    with open(filepath) as f:
        text = f.read()
    if seed_chosen_here:
        # Record the seed chosen here in the results folder's copy, so
        # the run (e.g. its synthetic reference population) can be
        # reproduced -- a null numpy_seed there would lose it. Later runs
        # continuing from this one (next_runprops.txt) inherit it.
        text = set_runprops_value(text, 'numpy_seed', runprops['numpy_seed']) or text
    _RUNPROPS_TEXT[newpath] = text
    with open(os.path.join(newpath, 'runprops.txt'), 'w') as f:
        f.write(text)

    if runprops['chain_file'] is not None:
        shutil.copy(run_chain, os.path.join(newpath, 'chain.h5'))
        runprops['chain_file'] = os.path.join(newpath, 'chain.h5')

    if ref_pop_path is not None:
        shutil.copy(ref_pop_path, os.path.join(newpath, ref_pop))

    return runprops


def is_mpi_driver():
    """
    True on the MPI rank that drives emcee (rank 0, which schwimmbad's
    MPIPool makes the master), or when not running under MPI at all. Only
    this rank should create a results folder: the worker ranks just
    evaluate log_posterior, and each one creating its own timestamped
    folder left stray near-empty copies whenever ranks straddled a
    second boundary at startup.
    """
    try:
        from mpi4py import MPI
    except ImportError:
        return True
    return MPI.COMM_WORLD.Get_rank() == 0


def mark_running(results_folder, run_dir=None):
    """
    Write a RUNNING marker into `results_folder`, so a live run's folder
    is distinguishable from an abandoned one. mark_finished() removes it
    and mark_crashed() swaps it for CRASHED, so a RUNNING left behind on
    a run that isn't running means it was killed outright (e.g. SIGKILL,
    or mpiexec aborting the driver).
    """
    with open(os.path.join(results_folder, RUNNING_MARKER), "w") as f:
        f.write("This run is in progress -- do not delete this folder.\n"
                f"started: {datetime.datetime.now().isoformat()}\n"
                f"host: {socket.gethostname()}\n"
                f"pid: {os.getpid()}\n"
                f"run_dir: {run_dir}\n")


def mark_finished(results_folder):
    """Remove `results_folder`'s RUNNING marker once the run completes."""
    path = os.path.join(results_folder, RUNNING_MARKER)
    if os.path.exists(path):
        os.remove(path)


def mark_crashed(results_folder):
    """
    Replace `results_folder`'s RUNNING marker with a CRASHED file holding
    the current exception's traceback. Call from inside an except block.
    """
    os.makedirs(results_folder, exist_ok=True)
    with open(os.path.join(results_folder, CRASHED_MARKER), "w") as f:
        f.write(f"crashed: {datetime.datetime.now().isoformat()}\n\n")
        f.write(traceback.format_exc())
    mark_finished(results_folder)


def ensure_results_folder(results_folder):
    """
    Make sure `results_folder` still exists before writing into it,
    recreating it (with its runprops.txt copy, if this process created
    the folder, and a RUNNING marker) and warning if it was deleted
    mid-run -- so a deleted folder costs the files already written there,
    not the whole in-memory chain.
    """
    if os.path.isdir(results_folder):
        return
    print(f"WARNING: results folder {results_folder} was deleted mid-run; "
          "recreating it. Files already written there (e.g. "
          "burnin_end.csv) are lost.")
    os.makedirs(results_folder, exist_ok=True)
    text = _RUNPROPS_TEXT.get(results_folder)
    if text is not None:
        with open(os.path.join(results_folder, "runprops.txt"), "w") as f:
            f.write(text)
    mark_running(results_folder)
