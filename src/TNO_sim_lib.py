"""
Parameter draws, common random numbers, detection function and prior for
the simulator, all driven by runprops.

Every moon-like/wide/orbital parameter distribution is defined in
runprops.txt as an eval'able Python expression string (with `rng`, a
numpy Generator, and -- for orbital params -- `params`, the current
moon-level hyperparameter record, in scope), so a run's runprops.txt,
copied into its results folder, is a complete record of its model.

Moon-like/wide parameter sets are numpy structured scalars (e.g.
`params["fb"]`): dict-like field access, but a real dtype that converts
to/from emcee's flat theta array via numpy.lib.recfunctions.
"""
import functools
import os

import numpy as np
import pandas as pd
from numpy.lib import recfunctions as rfn
from scipy import special

# Process-wide Generator, not reseeded by runprops' numpy_seed: each
# process/MPI rank gets its own from OS entropy at import time. It is
# module-level so it is never pickled through emcee's MPIPool args --
# pickling a live Generator per task would re-send the same unadvanced
# snapshot to a worker on every call, making its draws identical.
rng = np.random.default_rng()


# Per-object random quantities besides the orbital elements that
# Population draws from a uniform under common random numbers (see
# crn_uniforms()).
CRN_BASE_NAMES = ("binary", "dm", "detect")


@functools.lru_cache(maxsize=8)
def _crn_uniforms_cached(seed, n, names):
    u = np.random.default_rng(seed).random((len(names), n))
    u.setflags(write=False)
    return dict(zip(names, u))


def crn_uniforms(seed, n, runprops):
    """
    Common random numbers: one fixed uniform per object per random
    quantity -- CRN_BASE_NAMES plus every orb_param_names entry --
    generated from `seed`, so every likelihood evaluation (on every MPI
    rank) sees the same uniforms for the same object.

    Population turns these into draws through inverse CDFs (u < fb for
    binarity, ndtri for dm, the runprops `lambda u: ...` orbital
    expressions), so changing theta moves each simulated binary smoothly
    instead of reshuffling which random numbers land on which object.
    Reseeding the samplers can't do that: how many numbers rng.beta
    consumes depends on its parameters, and how many binaries there are
    depends on fb, shifting every later draw.

    Cached per (seed, n, names): the same read-only arrays are reused
    across every evaluation in a run.

    Returns a dict name -> float64 array of shape (n,).
    """
    names = CRN_BASE_NAMES + tuple(runprops["orb_param_names"])
    return _crn_uniforms_cached(seed, n, names)


def _dtype(names):
    return [(name, np.float64) for name in names]


@functools.lru_cache(maxsize=None)
def _compile_expr(expr):
    """
    Compile a runprops eval'able expression string once and cache the
    code object (process-wide, keyed on the string). The same few
    expressions are eval'd for every binary on every likelihood
    evaluation, and eval() of a string recompiles it each time; eval()
    accepts the cached code object in its place.
    """
    return compile(expr, "<runprops>", "eval")


def _draw_record(names, exprs):
    """Eval one expression per name; pack them into a structured scalar."""
    arr = np.zeros(1, dtype=_dtype(names))
    for name, expr in zip(names, exprs):
        arr[name] = eval(_compile_expr(expr), {"rng": rng, "np": np}, {})
    return arr[0]


def draw_moon_params(runprops):
    """Draw a moon-like hyperparameter record from moon_<name> exprs."""
    names = runprops["moon_param_names"]
    exprs = [runprops[f"moon_{name}"] for name in names]
    return _draw_record(names, exprs)


def draw_wide_params(runprops, crn=False):
    """
    Draw a wide-binary hyperparameter record from runprops' wide_<name>
    expressions. Reuses moon_param_names for the field set, since wide
    binaries share the same parameter shape.

    Population redraws this on every likelihood evaluation, so with
    common random numbers on (`crn`), a wide_<name> expression that draws
    from `rng` would make log-L noisy again; that raises ValueError.
    """
    names = runprops["moon_param_names"]
    exprs = [runprops[f"wide_{name}"] for name in names]
    if crn:
        for name, expr in zip(names, exprs):
            if "rng" in _compile_expr(expr).co_names:
                raise ValueError(
                    f"crn_seed is set, but wide_{name} ({expr!r}) draws "
                    "from rng, which is redrawn every evaluation -- use a "
                    "constant.")
    return _draw_record(names, exprs)


def _draw_n(fn, n, u=None, name=None):
    """
    Call a runprops orbital-element lambda for `n` draws at once.

    A lambda whose argument is named `u` (e.g. "lambda u: 360.0 * u") is
    an inverse CDF: it's called with n uniforms -- `u` if given (common
    random numbers, see crn_uniforms()), else fresh ones from `rng` --
    and must return n values. Any other one-argument lambda (e.g.
    "lambda n: rng.uniform(0.0, 360.0, n)") is called once with n and
    must return n values (or a scalar, broadcast to n). A zero-argument
    lambda (e.g. "lambda: rng.uniform(0.0, 360.0)", as in older runs'
    runprops.txt) is called n times in a Python loop.

    Raises ValueError if `u` is given (common random numbers are on) but
    `fn` draws from `rng` itself instead of taking `u`: its draws would
    be fresh noise on every evaluation, silently undoing CRN.
    """
    code = fn.__code__
    if code.co_argcount == 1 and code.co_varnames[0] == "u":
        out = fn(rng.random(n) if u is None else u)
    else:
        if u is not None and "rng" in code.co_names:
            raise ValueError(
                f"crn_seed is set, but orbital expression {name!r} draws "
                f"from rng instead of taking uniforms -- rewrite it as an "
                f"inverse CDF, e.g. \"lambda u: ...\" (see crn_uniforms()).")
        if code.co_argcount == 0:
            return np.fromiter((fn() for _ in range(n)), dtype=np.float64,
                               count=n)
        out = fn(n)
    out = np.asarray(out, dtype=np.float64)
    return np.broadcast_to(out, (n,)) if out.ndim == 0 else out


def draw_orbit_params(moon_params, runprops, n, uniforms=None):
    """
    Draw `n` independent sets of orbital elements (a, e, i, w, Om, mu),
    one per binary, from runprops' orbital-element lambda expressions.
    Each is eval'd with `params` bound to `moon_params` (the walker's
    current moon-level hyperparameters, e.g. params["log_ka"]) and
    `special` (scipy.special, for inverse CDFs like
    special.betaincinv), then called once for all n draws (see
    _draw_n()). `uniforms`, if given, maps each name to its n common
    random numbers (see crn_uniforms()).

    Returns a dict name -> float64 array of shape (n,).
    """
    names = runprops["orb_param_names"]
    namespace = {"rng": rng, "np": np, "special": special,
                 "params": moon_params}
    return {name: _draw_n(eval(_compile_expr(runprops[name]), namespace), n,
                          None if uniforms is None else uniforms[name], name)
            for name in names}


def call_det_prob(fn, sep, dm):
    """
    Evaluate a det_prob function on arrays of sep/dm. Tries a single
    vectorized call first; a scalar-only function (e.g. one using
    `if`/`and`/`not`, which raise on arrays) falls back to a per-element
    loop.
    """
    sep = np.asarray(sep, dtype=np.float64)
    dm = np.asarray(dm, dtype=np.float64)
    try:
        out = np.asarray(fn(sep, dm), dtype=np.float64)
        if out.ndim == 0:
            return np.full(sep.shape, out)
        if out.shape == sep.shape:
            return out
    except (ValueError, TypeError):
        pass
    return np.fromiter((fn(s, d) for s, d in zip(sep, dm)),
                       dtype=np.float64, count=sep.size)


class _RunpropsDetProb:
    """
    Picklable det_prob callable built from runprops' `det_prob` eval'able
    lambda expression string. A bare compiled lambda can't be pickled,
    but det_prob_fn is part of emcee's sampler args, which
    schwimmbad.MPIPool pickles to ship each task to a worker rank. This
    wrapper pickles as just its source expression (via
    __getstate__/__setstate__) and re-evals it once on unpickling, never
    per call.

    Called with arrays of sep/dm (see Population.apply_detection()); a
    scalar-only expression still works, via call_det_prob()'s loop.
    """
    def __init__(self, expr):
        self.expr = expr
        self._fn = eval(_compile_expr(expr), {"rng": rng, "np": np})

    def __call__(self, sep, dm):
        return call_det_prob(self._fn, sep, dm)

    def __getstate__(self):
        return self.expr

    def __setstate__(self, expr):
        # Runs on every MPIPool task's unpickling; the _compile_expr
        # cache means only the first one in a process compiles.
        self.expr = expr
        self._fn = eval(_compile_expr(expr), {"rng": rng, "np": np})


def load_det_prob(runprops):
    """
    Build the detection-probability callable from runprops' `det_prob`
    eval'able lambda expression string, (sep, dm) -> bool or
    probability, elementwise over arrays.

    Returns a _RunpropsDetProb, not a bare lambda -- safe to pass through
    emcee's MPIPool to worker ranks (see its docstring).
    """
    return _RunpropsDetProb(runprops["det_prob"])


def moon_params_to_array(moon_params):
    """Structured moon-params record -> flat float64 array (theta)."""
    return rfn.structured_to_unstructured(
        np.array([moon_params]))[0].astype(np.float64)


def moon_params_from_array(theta, runprops):
    """Flat theta -> structured record keyed by moon_param_names."""
    names = runprops["moon_param_names"]
    return rfn.unstructured_to_structured(
        np.array([theta], dtype=np.float64), dtype=_dtype(names))[0]


def save_walker_positions(positions, runprops, results_folder,
                          filename="burnin_end.csv"):
    """
    Write a (nwalkers, ndim) array of flat moon-like parameter vectors --
    e.g. an emcee State's .coords right after burn-in -- to
    results_folder/filename, one row per walker, columns in
    moon_param_names order, so a later run can seed its walkers from it
    (see load_walker_positions()).

    Returns the path written.
    """
    names = runprops["moon_param_names"]
    path = os.path.join(results_folder, filename)
    pd.DataFrame(np.asarray(positions), columns=names).to_csv(path,
                                                              index=False)
    return path


def load_walker_positions(path, runprops, nwalkers):
    """
    Inverse of save_walker_positions(): load a (nwalkers, ndim) array of
    flat moon-like parameter vectors from a CSV with one row per walker
    and moon_param_names-ordered columns, for seeding emcee_walker()'s
    initial walker positions.

    Raises ValueError if the file's columns don't match moon_param_names
    (order included), or its row count doesn't match `nwalkers`.
    """
    names = runprops["moon_param_names"]
    df = pd.read_csv(path)
    if list(df.columns) != list(names):
        raise ValueError(
            f"{path}: columns {list(df.columns)} don't match "
            f"moon_param_names {list(names)}"
        )
    if len(df) != nwalkers:
        raise ValueError(
            f"{path}: has {len(df)} rows but nwalkers is {nwalkers} -- "
            "can't seed one walker position per row otherwise."
        )
    return df.to_numpy(dtype=np.float64)


def param_bounds(runprops):
    """
    runprops' param_bounds (JSON [lo, hi] pairs, null = unbounded) ->
    {name: (lo, hi)} with +-inf for null.
    """
    bounds = {}
    for name, bound in runprops["param_bounds"].items():
        lo, hi = bound
        bounds[name] = (-np.inf if lo is None else lo,
                        np.inf if hi is None else hi)
    return bounds


def log_prior(params, runprops):
    """
    Uniform prior over runprops' param_bounds, in moon_param_names order.
    Returns 0.0 if every parameter is within bounds, -inf otherwise.

    `params` is a moon-like structured record (see
    moon_params_from_array()), not raw theta.
    """
    bounds = param_bounds(runprops)
    for name in runprops["moon_param_names"]:
        lo, hi = bounds[name]
        if not (lo <= params[name] <= hi):
            return -np.inf
    return 0.0
