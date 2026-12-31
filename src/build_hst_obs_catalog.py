#!/usr/bin/env python3
"""
Build a reference-population catalog from a table of HST TNO visits.

Input (data/tno_observation_table.csv, no header), one row per visit:
    MPC number (blank if unnumbered), MPC designation, HST program,
    HST visit, HST instrument(s)

Output has the same columns as fetch_tnbs_catalog.py's
tnbs_first_detections_*.csv, filled as far as these data allow, plus
provenance columns. One row per object: its earliest visit with a
resolved companion (tnbs_resolved) if it has one, otherwise its
earliest visit; n_visits counts all of its visits. --all-visits keeps
every visit instead, flagging the chosen one in `selected`. Writes
data/hst_tno_observations_unique.csv (one per object) or, with
--all-visits, data/hst_tno_observations.csv. Every row
is a target, so it can be used directly as a run's reference_pop: rows
without a resolved companion have NaN sep/pa and count as targets with
no detected binary.

Where each column comes from:
  * obs_time_utc -- MAST: midpoint of the visit's science exposures
    (visit = characters 5-6 of the HST rootname); visit_start/end_utc
    give the full span.
  * x, y, z, horizons_delta_au -- JPL HORIZONS geocentric J2000
    ecliptic astrometric position at obs_time_utc [km, au], as in
    fetch_tnbs_catalog.py.
  * H_combined -- the TNBS page's H_V for known binaries, otherwise
    HORIZONS's (MPC) H. H is the primary's own H: H_combined plus
    2.5 log10(1 + 10^(-0.4 dm)) for known binaries, else H_combined.
  * dm, orbit_status, page -- Grundy's TNBS pages, for objects listed
    there (matched by MPC number or designation); NaN otherwise.
  * dx, dy, sep, sep_km, pa, pa_eq_ne, pa_atan2_dy_dx, page_delta_au,
    radec_offset_arcsec -- only when the TNBS page has an HST astrometry
    row within --match-days of the visit (tnbs_resolved = True); same
    conventions as fetch_tnbs_catalog.py.
  * pointing_offset_arcsec -- QA: angle between HORIZONS's position and
    the MAST footprint centre of the visit's first exposure. Footprint
    centres can sit tens of arcsec from the target (e.g. WFPC2), so
    only very large values point to a wrong object or visit.

MAST, HORIZONS and TNBS responses are cached in --cache, so a rerun is
offline and fast. Needs requirements-catalog.txt.

Usage:
    python src/build_hst_obs_catalog.py [--table TABLE.csv]
        [--out OUT.csv] [--all-visits] [--cache DIR]
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.time import Time

from fetch_tnbs_catalog import (AU_KM, BASE_URL, ecliptic_pa,
                                eq_to_ecl, fetch, horizons_id,
                                parse_astrometry, parse_page, parse_status,
                                parse_time, radec_to_vec)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TABLE = PROJECT_ROOT / "data" / "tno_observation_table.csv"
DEFAULT_OUT = PROJECT_ROOT / "data" / "hst_tno_observations_unique.csv"
DEFAULT_OUT_ALL = PROJECT_ROOT / "data" / "hst_tno_observations.csv"
DEFAULT_CACHE = PROJECT_ROOT / "results" / "catalog_cache"

# Same order as the tnbs_first_detections_*.csv catalogs.
TNBS_COLUMNS = ["Name", "x", "y", "z", "H", "sep", "sep_km", "pa", "dm",
                "H_combined", "pa_eq_ne", "pa_atan2_dy_dx", "dx", "dy",
                "obs_time_utc", "instrument", "orbit_status",
                "horizons_id", "page_delta_au", "horizons_delta_au",
                "radec_offset_arcsec", "page"]
ROOTNAME = re.compile(r"^[a-z][a-z0-9]{8}$")
DESIGNATION = re.compile(r"\d{4} [A-Z]{2}\d*")


def read_table(path):
    """The visit table, with string number/designation/visit columns."""
    table = pd.read_csv(path, header=None, dtype=str, keep_default_na=False,
                        names=["mpc_number", "designation", "hst_program",
                               "hst_visit", "hst_instrument"])
    for col in table:
        table[col] = table[col].str.strip()
    table["hst_visit"] = table["hst_visit"].str.upper()
    return table


def mast_visits(program, cache_dir):
    """
    Per-visit summary of one HST program's science exposures from MAST:
    DataFrame indexed by visit with t_min/t_max [MJD], s_ra/s_dec [deg]
    of the first exposure, target_name and instrument_name(s).
    """
    path = cache_dir / f"mast_{program}.csv"
    if path.exists():
        obs = pd.read_csv(path, dtype={"obs_id": str})
    else:
        from astroquery.mast import Observations
        table = Observations.query_criteria(
            proposal_id=str(program), obs_collection="HST",
            intentType="science")
        cols = ["obs_id", "t_min", "t_max", "s_ra", "s_dec",
                "target_name", "instrument_name"]
        obs = table[cols].to_pandas()
        obs.to_csv(path, index=False)
    # Drop HAP/association products; keep exposure rootnames.
    obs = obs[obs["obs_id"].str.match(ROOTNAME.pattern)].copy()
    obs["visit"] = obs["obs_id"].str[4:6].str.upper()
    obs = obs.sort_values("t_min")
    return obs.groupby("visit").agg(
        t_min=("t_min", "min"), t_max=("t_max", "max"),
        s_ra=("s_ra", "first"), s_dec=("s_dec", "first"),
        target_name=("target_name", "first"),
        instrument_name=("instrument_name",
                         lambda s: "+".join(sorted(set(s)))))


def horizons_vectors(hid, jds_utc, cache_dir):
    """
    HORIZONS geocentric ecliptic astrometric vectors of `hid` at the
    given UTC Julian dates: dict jd_utc -> (xyz [km], H). Cached per
    object; queries HORIZONS only for epochs not cached yet.
    """
    path = cache_dir / ("horizons_" + re.sub(r"\W", "_", hid) + ".json")
    cache = json.loads(path.read_text()) if path.exists() else {}
    keys = [f"{jd:.6f}" for jd in jds_utc]
    missing = [jd for jd, k in zip(jds_utc, keys) if k not in cache]
    if missing:
        from astroquery.jplhorizons import Horizons
        tdb = Time(missing, format="jd", scale="utc").tdb.jd
        for attempt in range(6):
            try:
                vec = Horizons(id=hid, id_type="smallbody", location="500",
                               epochs=list(tdb)).vectors(
                    refplane="ecliptic", aberrations="astrometric")
                break
            except Exception as err:  # noqa: BLE001
                # Retry only HORIZONS being busy (HTTP 503/502/429).
                if attempt == 5 or not re.search(r"\b(429|50[23])\b",
                                                 str(err)):
                    raise
                time.sleep(5 * 2 ** attempt)
        for jd, t in zip(missing, tdb):
            i = int(np.argmin(np.abs(np.asarray(vec["datetime_jd"]) - t)))
            h = vec["H"][i]
            cache[f"{jd:.6f}"] = {
                "xyz": [float(vec[c][i]) * AU_KM for c in "xyz"],
                "H": None if np.ma.is_masked(h) else float(h)}
        path.write_text(json.dumps(cache))
    return {jd: (np.array(cache[k]["xyz"]),
                 np.nan if cache[k]["H"] is None else cache[k]["H"])
            for jd, k in zip(jds_utc, keys)}


def tnbs_index(cache_dir):
    """Map MPC number and designation -> (page, name, orbit status)."""
    index = {}
    for page, name, status in parse_status(fetch("status.html", cache_dir)):
        hid = horizons_id(name)
        if hid.endswith(";"):
            index[hid[:-1]] = (page, name, status)
        m = DESIGNATION.search(name)
        if m:
            index[m.group(0)] = (page, name, status)
    return index


def angle_arcsec(u, v):
    """Angle between unit vectors u and v [arcsec]."""
    return np.degrees(np.arccos(np.clip(np.dot(u, v), -1.0, 1.0))) * 3600.0


def build_row(obs, visit, xyz, h_horizons, tnbs, match_days):
    """One output row (dict) for one visit; see the module docstring."""
    number, desig = obs["mpc_number"], obs["designation"]
    row = dict.fromkeys(TNBS_COLUMNS, np.nan)
    row.update({
        "Name": f"{number} ({desig})" if number else desig,
        "instrument": "HST/" + obs["hst_instrument"],
        "horizons_id": f"{number};" if number else desig,
        "mpc_number": number, "designation": desig,
        "hst_program": obs["hst_program"], "hst_visit": obs["hst_visit"],
        "hst_instrument": obs["hst_instrument"],
        "tnbs_binary": tnbs is not None, "tnbs_resolved": False})
    if visit is None:
        return row
    t_mid = Time((visit["t_min"] + visit["t_max"]) / 2.0, format="mjd",
                 scale="utc")
    row.update({
        "obs_time_utc": t_mid.isot,
        "visit_start_utc": Time(visit["t_min"], format="mjd",
                                scale="utc").isot,
        "visit_end_utc": Time(visit["t_max"], format="mjd",
                              scale="utc").isot,
        "mast_target": visit["target_name"],
        "mast_instrument": visit["instrument_name"]})

    h_comb, dm, rows = h_horizons, np.nan, []
    if tnbs is not None:
        page, name, status, h_v, dm, rows = tnbs
        row.update({"Name": name, "orbit_status": status,
                    "page": BASE_URL + page, "dm": dm})
        if np.isfinite(h_v):
            h_comb = h_v
    row["H_combined"] = h_comb
    row["H"] = (h_comb + 2.5 * np.log10(1.0 + 10.0 ** (-0.4 * dm))
                if np.isfinite(dm) else h_comb)
    if xyz is None:
        return row

    dist = np.linalg.norm(xyz)
    los = xyz / dist
    row.update({"x": xyz[0], "y": xyz[1], "z": xyz[2],
                "horizons_delta_au": dist / AU_KM})
    point = eq_to_ecl(radec_deg_to_vec(visit["s_ra"], visit["s_dec"]))
    row["pointing_offset_arcsec"] = angle_arcsec(los, point)

    # TNBS astrometry taken during (or within match_days of) this visit.
    lo, hi = visit["t_min"] - match_days, visit["t_max"] + match_days
    near = [(abs(parse_time(c[0]).mjd - t_mid.mjd), c) for c in rows
            if lo <= parse_time(c[0]).mjd <= hi]
    if near:
        c = min(near, key=lambda p: p[0])[1]
        dx, dy = float(c[5]), float(c[7])
        sep = np.hypot(dx, dy)
        row.update({
            "tnbs_resolved": True, "dx": dx, "dy": dy, "sep": sep,
            "sep_km": np.radians(sep / 3600.0) * dist,
            "pa": ecliptic_pa(los, dx, dy),
            "pa_eq_ne": np.degrees(np.arctan2(dx, dy)) % 360.0,
            "pa_atan2_dy_dx": np.degrees(np.arctan2(dy, dx)) % 360.0,
            "page_delta_au": float(c[4]),
            "radec_offset_arcsec": angle_arcsec(
                los, eq_to_ecl(radec_to_vec(c[2], c[3])))})
    return row


def radec_deg_to_vec(ra, dec):
    """RA, Dec [deg] -> equatorial unit vector."""
    a, d = np.radians(ra), np.radians(dec)
    return np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a),
                     np.sin(d)])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--table", default=str(DEFAULT_TABLE),
                        help="visit table csv (default: %(default)s)")
    parser.add_argument("--out", default=None,
                        help=f"output csv (default: {DEFAULT_OUT}, or "
                             f"{DEFAULT_OUT_ALL} with --all-visits)")
    parser.add_argument("--all-visits", action="store_true",
                        help="keep every visit, not one per object")
    parser.add_argument("--match-days", type=float, default=0.5,
                        help="max gap between a visit and a TNBS "
                             "astrometry row to use it [days] "
                             "(default: %(default)s)")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE),
                        help="cache directory (default: %(default)s)")
    parser.add_argument("--threads", type=int, default=2,
                        help="parallel HORIZONS queries (default: "
                             "%(default)s)")
    args = parser.parse_args()
    if args.out is None:
        args.out = str(DEFAULT_OUT_ALL if args.all_visits else DEFAULT_OUT)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    table = read_table(args.table)
    print(f"{len(table)} visits of "
          f"{table['designation'].nunique()} objects")

    # MAST: visit times and pointings.
    visits = {p: mast_visits(p, cache) for p in table["hst_program"].unique()}
    visit_of = []
    for _, obs in table.iterrows():
        v = visits[obs["hst_program"]]
        visit_of.append(v.loc[obs["hst_visit"]]
                        if obs["hst_visit"] in v.index else None)
    no_visit = [i for i, v in enumerate(visit_of) if v is None]

    # TNBS: binary properties for objects Grundy lists.
    index = tnbs_index(cache)
    tnbs_of = {}
    for number, desig in table[["mpc_number", "designation"]].drop_duplicates(
            ).itertuples(index=False):
        hit = index.get(number) if number else None
        hit = hit or index.get(desig)
        if hit:
            page_html = fetch(hit[0], cache)
            h_v, dm, _ = parse_page(page_html)
            tnbs_of[desig] = (*hit, h_v, dm, parse_astrometry(page_html))

    # HORIZONS: one query per object, all of its visit epochs at once.
    epochs = {}
    for i, v in enumerate(visit_of):
        if v is not None:
            obs = table.iloc[i]
            hid = (f"{obs['mpc_number']};" if obs["mpc_number"]
                   else obs["designation"])
            jd = Time((v["t_min"] + v["t_max"]) / 2.0, format="mjd",
                      scale="utc").jd
            epochs.setdefault(hid, []).append((i, jd))

    def query(item):
        hid, pairs = item
        try:
            got = horizons_vectors(hid, [jd for _, jd in pairs], cache)
            return {i: got[jd] for i, jd in pairs}, None
        except Exception as err:  # noqa: BLE001 -- report and move on
            return {}, f"{hid}: {err}".splitlines()[0]

    vectors, failed = {}, []
    with ThreadPoolExecutor(args.threads) as pool:
        for n, (got, err) in enumerate(pool.map(query, epochs.items()), 1):
            vectors.update(got)
            if err:
                failed.append(err)
            if n % 50 == 0:
                print(f"  HORIZONS: {n}/{len(epochs)} objects")

    rows = []
    for i, obs in table.iterrows():
        xyz, h = vectors.get(i, (None, np.nan))
        rows.append(build_row(obs, visit_of[i], xyz, h,
                              tnbs_of.get(obs["designation"]),
                              args.match_days))
    catalog = pd.DataFrame(rows)
    catalog["n_visits"] = catalog.groupby("designation")[
        "designation"].transform("size")
    # Per object: earliest resolved visit, else earliest visit.
    order = catalog.assign(t=pd.to_datetime(catalog["obs_time_utc"]))
    order = order.sort_values(["tnbs_resolved", "t"],
                              ascending=[False, True], na_position="last")
    chosen = order.drop_duplicates("designation").index
    catalog["selected"] = catalog.index.isin(chosen)
    if not args.all_visits:
        catalog = catalog[catalog["selected"]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(args.out, index=False)
    print(f"\nWrote {len(catalog)} rows to {args.out}")
    print(f"  {catalog['tnbs_binary'].sum()} rows of TNBS binaries "
          f"({len(tnbs_of)} objects), {catalog['tnbs_resolved'].sum()} "
          "with matching astrometry (sep/pa filled)")
    if no_visit:
        print(f"\n{len(no_visit)} visits not found in MAST:")
        for i in no_visit:
            obs = table.iloc[i]
            print(f"  {obs['designation']} program {obs['hst_program']} "
                  f"visit {obs['hst_visit']}")
    if failed:
        print(f"\n{len(failed)} HORIZONS queries failed:")
        for err in failed:
            print(f"  {err}")


if __name__ == "__main__":
    main()
