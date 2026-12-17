#!/usr/bin/env python
"""End-to-end check of the pipeline on tiny synthetic data (CPU, a few minutes). Checks that every mode runs
and gives finite numbers; it says nothing about physics.

    python smoke.py                    # spectral, mask, mask+eps1, mth, mth+cmap
    python smoke.py spectral mask      # a subset
    python smoke.py --keep DIR         # keep the synthetic data and outputs in DIR
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import h5py
import healpy as hp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {"spectral": ["spectral"], "mask": ["mask"], "mask_eps1": ["mask", "eps1"],
         "mth": ["mth"], "mth_cmap": ["mth", "cmap"]}


def make_data(d):
    rng = np.random.default_rng(0)
    nev, ns = 4, 600
    ra0, dec0 = rng.uniform(1, 5, nev), rng.uniform(-0.6, 0.6, nev)
    m1 = rng.uniform(25, 45, (nev, 1)) * rng.normal(1, 0.06, (nev, ns))
    m2 = m1 * rng.uniform(0.7, 0.95, (nev, ns))
    dL = rng.uniform(0.8, 1.4, (nev, 1)) * rng.normal(1, 0.12, (nev, ns))           # Gpc
    with h5py.File(f"{d}/gwtc6_far0.25_PE.h5", "w") as f:
        g = f.create_group("posteriors")
        for k, v in dict(m1det=m1, m2det=m2, dL=dL, ra=ra0[:, None] + rng.normal(0, 0.06, (nev, ns)),
                         dec=dec0[:, None] + rng.normal(0, 0.06, (nev, ns))).items():
            g[k] = v
    np.save(f"{d}/gwtc6_far0.25_PE_pe_prior.npy", dL**2)
    n = 20000
    i1 = rng.uniform(5, 100, n)
    i2 = rng.uniform(5, i1)
    idl = rng.uniform(0.05, 6, n)
    with h5py.File(f"{d}/gwtc6_far0.25_injections.h5", "w") as f:
        f.attrs["Ngen"], f.attrs["Tobs"] = 2 * n, 1.0
        for k, v in dict(m1det=i1, m2det=i2, dL=idl, snr=np.full(n, 20.0),
                         log_pdraw=-np.log(95 * (i1 - 5) * 5.95)).items():
            f[k] = v
    ng = 60000                                                                       # degrees on disk
    with h5py.File(f"{d}/glade_plus_ks_catalog.h5", "w") as f:
        f["ra_gal"] = rng.uniform(0, 360, ng)
        f["dec_gal"] = np.degrees(np.arcsin(rng.uniform(-1, 1, ng)))
        f["z_cgal"] = 0.6 * rng.uniform(0, 1, ng) ** (1 / 3)
        f["z_err"] = np.full(ng, 0.001)
        f["K_mag"] = rng.normal(13.0, 0.8, ng)
    mth = np.full(hp.nside2npix(128), 13.5)
    for name in ("mth_map_GLADEplus_bandK_nside128_pixel_indexNone_mingals1.fits",
                 "mth_map_chimera_icarogwrecipe_nside128_pixel_indexNone_mingals1.fits"):
        hp.write_map(f"{d}/{name}", mth, overwrite=True, dtype=np.float64)


def fiducial_point(layers, sets):
    """Middle value of each prior, plus physically sensible values where the middle gives zero likelihood."""
    sys.path.insert(0, HERE)
    import cfg as config_layers
    from priors import build_dist
    cfg = config_layers.load(layers, sets)
    specs = {**cfg["cosmo"]["priors"], **cfg["rate"]["priors"], **cfg["mass"]["priors"]}
    point = {k: float(build_dist(v).ppf(0.5)) for k, v in specs.items()}
    point.update(H0=70.0, gamma=2.7, kappa=3.0, zp=2.0, alpha_1=2.0, alpha_2=4.0, beta_bottom=1.0, beta_top=2.0,
                 mu_g_low=10.0, sigma_g_low=2.0, mu_g_high=35.0, sigma_g_high=5.0, lambda_g=0.2, lambda_1=0.5,
                 bottomsmooth=0.2, topsmooth=0.5, deep=0.3, m_low=1.0, m_high=150.0)
    return {k: point[k] for k in specs}


def run_case(d, name):
    site = f"{d}/site.toml"
    with open(site, "w") as f:
        f.write(f'[site]\ndata_dir = "{d}"\nchain_dir = "{d}/res_{name}"\n')
    layers = [site, "gwtc6", "bpl2p", *CASES[name]]
    sets = ["run.enable_gpu=false", "hyperlikelihood.z_grids_res=120", "hyperlikelihood.inj_neff=1",
            "cosmo.z_max=10.0"]
    if name != "spectral":
        sets += ["catalog.pixelization.nside_list=[32,16,8]", "catalog.z_int_res=200", "catalog.z_int_range=[1e-4,10.0]"]
    if name.startswith("mask"):
        sets += ["catalog.Nz_to_bin=100"]
    if name.startswith("mth"):
        sets += ["catalog.selection_nside=8"]
    med = f"{d}/medians_{name}.json"
    with open(med, "w") as f:
        json.dump(fiducial_point(layers, sets), f)
    cmd = [sys.executable, f"{HERE}/run.py", *layers, "--scan", "--medians", med, "--h0", "40,100,4"]
    for s in sets:
        cmd += ["--set", s]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=d)
    line = [x for x in r.stdout.splitlines() if x.startswith("H0 scan:")]
    if r.returncode or not line:
        print(f"FAIL {name}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
        return False
    out = line[0].split("-> ")[1]
    L = np.load(out)["loglike"]
    ok = bool(np.isfinite(L).all() and np.ptp(L) > 0)
    print(f"{'ok  ' if ok else 'FAIL'} {name:10s} lnL(H0=40..100) = {np.round(L, 2).tolist()}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases", nargs="*", default=[], help=f"subset of {list(CASES)}")
    ap.add_argument("--keep", default=None)
    a = ap.parse_args()
    d = os.path.abspath(a.keep) if a.keep else tempfile.mkdtemp(prefix="chimera_smoke_")
    os.makedirs(d, exist_ok=True)
    make_data(d)
    results = [run_case(d, c) for c in (a.cases or CASES)]
    print(f"{sum(results)}/{len(results)} passed  (data in {d})")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
