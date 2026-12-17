#!/usr/bin/env python
"""Rebuild the dark-siren caches for a set of config layers (no sampler).

    python build_caches.py laptop gwtc6 mth cmap bpl3p                  # old caches are moved aside, then rebuilt
    python build_caches.py laptop gwtc6 mask bpl2p --dry-run            # list what would be rebuilt
    python build_caches.py laptop gwtc6 mask bpl2p --reuse-catalog-caches   # new events, same galaxy masks/interpolants
    python build_caches.py laptop gwtc6 mask bpl2p --check-h0 --medians m.json

Rebuilt: pixelized GW sky, completeness masks and interpolants (mask), selection curve (mth), p_cat.
Old files are MOVED to <dir>/_old_caches_<timestamp>/, never deleted. A manifest is written next to p_cat.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cfg as config_layers
import run as runner                                  # reuse run.py's functions, so caches == what run.py would build


def cache_paths(cfg):
    run, cat = cfg["run"], cfg["catalog"]
    pix = cat["pixelization"]
    dir_catalog = cat.get("dir_catalog", run["dir_data"])
    nsl = "-".join(map(str, pix.get("nside_list", [8, 16, 32, 64, 128])))
    pixel = (f"{cat['gw_pixel_cache_prefix']}_pixelated_nsidelist{nsl}"
             f"_meanpixels{pix.get('mean_npixels_event', 15)}_skyconf{pix.get('sky_conf', 0.9)}_nestFalse.h5")
    paths = {"pixelized GW sky": pixel, "p_cat": cat.get("p_cat_cache")}
    if cat.get("completeness") == "mask":
        paths["completeness masks"] = os.path.join(dir_catalog, cat["mask_file"])
        paths["completeness interpolants"] = cat.get("compl_cache_file")
    if cat.get("selection_average"):
        paths["selection curve"] = cat.get("selection_curve_cache")   # it depends on the same settings as p_cat
    return {k: v for k, v in paths.items() if v}


def md5(path, n=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(n):
            h.update(chunk)
    return h.hexdigest()


def build(layers, sets=(), dry_run=False, keep=False, check_h0=False, medians=None, reuse_catalog_caches=False):
    """Rebuild every dark-siren cache for the composed config. Returns the sanity-stats dict.

    reuse_catalog_caches: completeness masks and interpolants depend only on the galaxy catalog, so a new set of
    GW events can reuse them: they are left untouched when they exist.
    """
    cfg = config_layers.load(layers, sets)
    run_cfg, cat_cfg = cfg["run"], cfg.get("catalog")
    if not cat_cfg:
        raise RuntimeError("no [catalog] section (spectral sirens need no caches)")

    paths = cache_paths(cfg)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    print("Caches for this config:")
    for k, p in paths.items():
        print(f"  {k:28s} {p}   [{'exists, %.1f MB' % (os.path.getsize(p)/1e6) if os.path.exists(p) else 'missing'}]")
    if dry_run:
        return None

    eps = float(cat_cfg.get("host_weight_eps", 0.0))
    # The GW pixel cache and the sky masks do not depend on the host-weight exponent: for eps != 0 they are shared with
    # the eps=0 caches and are left untouched (only the completeness interpolants and p_cat, which carry eps, are rebuilt).
    shared = {"pixelized GW sky", "completeness masks"} if eps != 0.0 else set()
    if eps != 0.0:
        print(f"host_weight_eps = {eps:g}: reusing shared eps-independent caches: {sorted(shared)}")
    if reuse_catalog_caches:
        shared |= {"completeness masks", "completeness interpolants"}
        print("reuse_catalog_caches: completeness masks + interpolants are GW-independent, kept as they are if they exist")
    if not keep:
        for k, p in paths.items():
            if k not in shared and os.path.exists(p):
                bdir = os.path.join(os.path.dirname(p) or ".", f"_old_caches_{stamp}")
                os.makedirs(bdir, exist_ok=True)
                shutil.move(p, os.path.join(bdir, os.path.basename(p)))
                print(f"  backed up {os.path.basename(p)} -> {bdir}/")

    # ---- environment first (CHIMERA reads it at import time), exactly as run.py ----
    os.environ["CHIMERA_ENABLE_GPU"] = str(run_cfg.get("enable_gpu", False)) if os.environ.get("BUILD_USE_GPU") else "False"
    os.environ["CHIMERA_USE_x64"] = str(run_cfg.get("use_x64", False))
    if run_cfg.get("chimera_path"):
        sys.path.insert(0, run_cfg["chimera_path"])

    import numpy as np
    import jax.numpy as jnp
    from CHIMERA import data
    from CHIMERA.cosmo import flrw
    from CHIMERA.population import compute_z_grids
    import CHIMERA

    t0 = time.time()
    dir_data = run_cfg["dir_data"]
    pe_gw = data.load_gw_pe_samples(os.path.join(dir_data, run_cfg["pe_file"]),
                                    parameters=["m1det", "m2det", "dL", "ra", "dec"], return_struct=True)
    pe_prior = jnp.load(os.path.join(dir_data, run_cfg["pe_prior_file"]))
    if np.allclose(np.asarray(pe_prior), 1.0):
        raise RuntimeError("ERROR: pe_prior_file is all ones -- the real PE prior is required.")
    pe_gw = pe_gw.update(pe_prior=pe_prior)

    cosmo_cfg = cfg.get("cosmo", {})
    cosmo = flrw(H0=cosmo_cfg.get("H0_fiducial", 67.9), Om0=cosmo_cfg.get("Om0", 0.3065), z_max=cosmo_cfg.get("z_max", 5.0))

    # 1. pixelization (cache missing -> built, with the real prior inside)
    print(f"[{time.time()-t0:5.0f}s] 1/3 pixelizing GW sky")
    theta = runner.pixelize_or_load_gw_catalog(data, pe_gw, cat_cfg.get("pixelization", {}),
                                               cache_prefix=cat_cfg.get("gw_pixel_cache_prefix"), nest=False)
    stored = np.asarray(theta.pe_prior)
    if np.allclose(stored, 1.0):
        raise RuntimeError("ERROR: pixelized cache stored pe_prior == 1 (PE prior was not attached).")
    pix = np.asarray(theta.pixels_opt_nsides)
    npix = (pix != -100).sum(1)
    print(f"        events={pix.shape[0]} max_npix={pix.shape[1]} mean_npix={npix.mean():.1f}  pe_prior range {stored.min():.3g}..{stored.max():.3g}")

    # 2+3. z-grids, completeness (masks + interpolants), p_cat -- all via run.py's build_galaxy_catalog
    h0_lo, h0_hi = cat_cfg.get("h0_grid_range") or runner._h0_prior_range(
        {**cfg.get("cosmo", {}).get("priors", {}), **cfg.get("rate", {}).get("priors", {})})
    z_grids = compute_z_grids(cosmo, pe_gw, cosmo_prior={"H0": [h0_lo, h0_hi]},
                              z_int_res=cfg.get("hyperlikelihood", {}).get("z_grids_res", 300),
                              z_conf_range=cat_cfg.get("z_conf_range", [0.1, 99.9]))
    print(f"[{time.time()-t0:5.0f}s] 2/3 completeness + 3/3 p_cat (the slow step: minutes)")
    gal_cat = runner.build_galaxy_catalog(cat_cfg, cosmo, theta, z_grids)

    # ---- sanity statistics ----
    p = np.asarray(gal_cat.p_cat); zg = np.asarray(gal_cat.z_grids)
    ok = p[:, :, 0] != -100
    integ = np.array([np.trapezoid(p[e, k], zg[e]) for e in range(p.shape[0]) for k in range(p.shape[1]) if ok[e, k]])
    ne = integ[integ > 0]
    stats = {
        "pixel_cache_pe_prior_min": float(stored.min()), "pixel_cache_pe_prior_max": float(stored.max()),
        "n_events": int(p.shape[0]), "max_npix": int(p.shape[1]), "mean_npix": float(npix.mean()),
        "p_cat_all_finite": bool(np.isfinite(p).all()),
        "n_empty_pixels": int((integ == 0).sum()), "n_pixels": int(integ.size),
        "pixel_integral_median": float(np.median(ne)), "pixel_integral_p01_p99": [float(x) for x in np.percentile(ne, [1, 99])],
        "pixel_integral_min_max": [float(ne.min()), float(ne.max())],
        "N_gal_total": float(np.sum(np.asarray(gal_cat.N_gal))),
    }
    print("        sanity:", json.dumps(stats))
    if not stats["p_cat_all_finite"]:
        raise RuntimeError("ERROR: non-finite values in p_cat")

    manifest = {"built": stamp, "layers": list(layers), "sets": list(sets), "config": cfg, "CHIMERA_version": CHIMERA.__version__,
                "p_cat_norm": "exact local quadrature", "host_weight_eps": eps, "stats": stats,
                "files": {k: {"path": v, "MB": round(os.path.getsize(v)/1e6, 2), "md5": md5(v)} for k, v in paths.items() if os.path.exists(v)}}
    stem = os.path.basename(cat_cfg["p_cat_cache"]).replace("p_cat_", "", 1).rsplit(".", 1)[0]     # e.g. gwtc5, gwtc5_eps1, gwtc6, gwtc6_eps1
    mname = {"gwtc5": "caches_manifest.json", "gwtc5_eps1": "caches_manifest_eps1.json"}.get(stem, f"caches_manifest_{stem}.json")
    mpath = os.path.join(os.path.dirname(cat_cfg["p_cat_cache"]), mname)
    json.dump(manifest, open(mpath, "w"), indent=1)
    print(f"[{time.time()-t0:5.0f}s] caches built; manifest -> {mpath}")

    if check_h0:
        if not medians:
            raise ValueError("--check-h0 needs --medians <json>")
        _, _, summary = runner.scan_h0(runner.setup(cfg), medians)
        print("H0 scan (hyperparameters fixed):", json.dumps(summary))
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layers", nargs="+")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep", action="store_true", help="do not move existing caches (they will be reused, not rebuilt!)")
    ap.add_argument("--check-h0", action="store_true", help="after building, scan H0 (hyperparameters fixed) and print mode/median")
    ap.add_argument("--medians", default=None, help="JSON of fixed hyperparameters for --check-h0")
    ap.add_argument("--reuse-catalog-caches", action="store_true",
                    help="keep the (GW-independent) completeness masks + interpolants if they exist; rebuild only pixelized sky + p_cat. "
                         "Use this when building for a new GW catalog (e.g. GWTC-6) with the same GLADE+ / completeness settings.")
    a = ap.parse_args()
    build(a.layers, a.sets, dry_run=a.dry_run, keep=a.keep, check_h0=a.check_h0, medians=a.medians,
          reuse_catalog_caches=a.reuse_catalog_caches)


if __name__ == "__main__":
    main()
