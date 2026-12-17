#!/usr/bin/env python
"""Hierarchical inference with CHIMERA: spectral or dark sirens, chosen by the config layers.

    python run.py laptop gwtc6 spectral bpl2p                       # sample
    python run.py laptop gwtc6 mth cmap bpl3p --restart
    python run.py laptop gwtc6 mask bpl2p --scan --medians m.json   # H0 scan, other parameters fixed
    python run.py laptop gwtc6 mask bpl2p --eval_points pts.npz     # likelihood at given points
    python run.py laptop gwtc6 mask bpl2p --print-config            # show the composed config and exit
    python run.py --list                                            # available layers

A [catalog] section (mode "mask" or "mth") switches to dark sirens. Caches are built by build_caches.py.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cfg as config_layers


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("layers", nargs="*", help="config layer names (or .toml files), any order")
    p.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE", help="override, e.g. sampler.n_total=1024")
    p.add_argument("--list", action="store_true", help="list the available layers and exit")
    p.add_argument("--print-config", action="store_true")
    p.add_argument("--restart", action="store_true", help="resume from the latest saved sampler state")
    p.add_argument("--eval_points", default=None, help="npz with one array per sampled parameter: evaluate there and exit")
    p.add_argument("--scan", action="store_true", help="H0 scan with the other parameters fixed to --medians")
    p.add_argument("--medians", default=None, help="JSON {parameter: value} used by --scan")
    p.add_argument("--h0", default="20,140,49", help="lo,hi,n for --scan")
    return p.parse_args(argv)


def check_grids(path, z_cached, z_grids):
    """A cached p_cat is only valid on the z grids it was computed on."""
    a, b = np.asarray(z_cached), np.asarray(z_grids)
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-4, atol=1e-5):
        raise ValueError(f"stale p_cat cache {path}: its z_grids {a.shape} differ from this config's {b.shape}. "
                         "Rebuild it with build_caches.py, or point p_cat_cache to a new name.")


def check_names(priors, mass_spec, cosmo, mass, rate):
    """CHIMERA silently ignores unknown hyperparameter names: refuse them here."""
    sampled = set(mass_spec.unpack({k: 0.0 for k in priors.params_keys}))
    known = set(cosmo.keys) | set(mass.keys) | set(rate.keys) | {"R0"}
    if sampled - known:
        raise ValueError(f"sampled parameter(s) unknown to the cosmo/mass/rate models: {sorted(sampled - known)}")


def resolve_latest_state(dir_chain, chain_label):
    """Mirror of the old scripts' --restart logic: prefer `<label>_final.state`,
    otherwise the highest-numbered `<label>_<N>.state` checkpoint, else None."""
    final_state = os.path.join(dir_chain, f"{chain_label}_final.state")
    if os.path.exists(final_state):
        return final_state
    state_files = [
        f for f in glob.glob(os.path.join(dir_chain, f"{chain_label}_*.state"))
        if not f.endswith("_final.state")
    ]
    if not state_files:
        return None
    return max(state_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))


def _h0_prior_range(cosmo_rate_priors_cfg, default=(10.0, 200.0)):
    """Best-effort [low, high] for H0, used only to size the per-event
    redshift grids in dark-siren mode (wider is always safe, just pricier
    -- it does not bias anything, `compute_z_grids` just needs *a* range
    that safely brackets the H0 prior). Falls back to `default` for any
    non-uniform/missing H0 prior; override explicitly with
    `[catalog] h0_grid_range = [lo, hi]` if your H0 prior isn't uniform."""
    h0_spec = cosmo_rate_priors_cfg.get("H0", {})
    if h0_spec.get("dist") == "uniform" and "low" in h0_spec and "high" in h0_spec:
        return float(h0_spec["low"]), float(h0_spec["high"])
    return default


def pixelize_or_load_gw_catalog(data, pe_gw, pix_cfg, cache_prefix=None, nest=False):
    """Pixelize the GW PE catalog, or load a previously-cached one.

    Mirrors `notebooks/darksiren_vs_spectral_h0.ipynb`'s Section 1: CHIMERA's
    `data.pixelize_gw_catalog(..., prefix=...)` auto-saves to an HDF5 file
    named from `prefix` + the pixelization settings, and
    `data.load_pixelated_gw_catalog(fname)` loads it back -- but
    `pixelize_gw_catalog` itself does not check for an existing file, so the
    caller (here, and in the notebook) has to branch on `os.path.exists`
    before calling it. A notebook run and a `run.py` run sharing the same
    `cache_prefix` reuse each other's cache.
    """
    nside_list = pix_cfg.get("nside_list", [8, 16, 32, 64, 128])
    mean_npixels_event = pix_cfg.get("mean_npixels_event", 15)
    sky_conf = pix_cfg.get("sky_conf", 0.9)

    fname = None
    if cache_prefix:
        print_list = "-".join(map(str, nside_list))
        fname = f"{cache_prefix}_pixelated_nsidelist{print_list}_meanpixels{mean_npixels_event}_skyconf{sky_conf}_nest{nest}.h5"

    if fname and os.path.exists(fname):
        print(f"[catalog] loading cached pixelated GW catalog from {fname}", flush=True)
        return data.load_pixelated_gw_catalog(fname)

    if fname:
        os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    theta_gw_pix = data.pixelize_gw_catalog(
        pe_gw, nside_list=nside_list, mean_npixels_event=mean_npixels_event,
        sky_conf=sky_conf, nest=nest, prefix=cache_prefix,
    )
    if fname:
        print(f"[catalog] cached pixelated GW catalog to {fname}", flush=True)
    return theta_gw_pix


def build_galaxy_catalog(cat_cfg, cosmo_fid, theta_gw_pix, z_grids):
    """TOML `[catalog]` section -> a CHIMERA `pixelated_catalog`, ready to
    pass as `population_module(..., gal_cat=...)`. Mirrors
    `notebooks/darksiren_vs_spectral_h0.ipynb`'s Sections 2-3 exactly:
    build the completeness object (`mask_completeness` or
    `mth_completeness`), wire it to the GW sky pixels, then precompute (or
    load a cached) `p_cat`/`N_gal`/`P_compl`.
    """
    from CHIMERA import data
    from CHIMERA.catalog.completeness import mask_completeness, mth_completeness
    from CHIMERA.catalog.catalog import precompute_p_cat, pixelated_catalog, save_p_cat, load_p_cat, catalog_P_compl
    from CHIMERA.utils.mags import SchechterLF

    which = cat_cfg.get("completeness")
    if which not in ("mask", "mth"):
        raise ValueError(f"[catalog].completeness must be 'mask' or 'mth', got {which!r}")

    dir_catalog = cat_cfg.get("dir_catalog", cat_cfg.get("dir_data", "."))
    gal_path = os.path.join(dir_catalog, cat_cfg["galaxy_catalog_file"])
    z_int_range = list(cat_cfg.get("z_int_range", [1e-4, 5.0]))

    sch_cfg = cat_cfg.get("schechter", {})
    schechter_kwargs = dict(
        alpha=sch_cfg.get("alpha", -1.09), M_star=sch_cfg.get("M_star", -23.39),
        M_bright=sch_cfg.get("M_bright", -27.0), M_faint=sch_cfg.get("M_faint", -19.0),
    )

    # Host-probability weight exponent: galaxy j is weighted by w_j = (L_j/L*)^eps (gwcosmo/icarogw eps).
    # 0 (default) = uniform weights, exactly the previous behaviour; 1 = luminosity-weighted hosts.
    # The weights enter the p_cat kernels AND the empirical completeness (observed weighted density over the
    # Schechter eps-weighted density), so eps != 0 needs its own cache files (names must contain "eps").
    eps = float(cat_cfg.get("host_weight_eps", 0.0))
    # [catalog].host_weight_kcorr = "K": include the K_s-band K-correction K(z) = -6 log10(1+z) in the luminosities entering the
    # weights (as icarogw's gwcosmo line-of-sight prior does). Only relevant for eps != 0; changes p_cat, so its cache name must
    # contain "kcorr" (an uncorrected p_cat is never reused). Not applied to the completeness threshold (icarogw uses K=0 there).
    kcorr = cat_cfg.get("host_weight_kcorr", None)
    if kcorr in (False, "", "none", "None"):
        kcorr = None
    if kcorr is not None and eps == 0.0:
        print("[catalog] host_weight_kcorr is irrelevant for host_weight_eps = 0 (uniform weights): ignored", flush=True)
        kcorr = None
    if kcorr is not None and "kcorr" not in os.path.basename(str(cat_cfg.get("p_cat_cache") or "")):
        raise ValueError(f"[catalog] host_weight_kcorr={kcorr!r} requires [catalog].p_cat_cache (and compl_cache_file for the mask "
                         "completeness) to be a file whose name contains 'kcorr', so a p_cat without the K-correction is never reused.")
    if kcorr is not None and which == "mask" and "kcorr" not in os.path.basename(str(cat_cfg.get("compl_cache_file") or "")):
        raise ValueError("[catalog] host_weight_kcorr with completeness='mask' also needs a compl_cache_file whose name contains 'kcorr'.")
    if eps != 0.0:
        for key in ["p_cat_cache"] + (["compl_cache_file"] if which == "mask" else []):
            if "eps" not in os.path.basename(str(cat_cfg.get(key) or "")):
                raise ValueError(
                    f"[catalog] host_weight_eps={eps:g} requires [catalog].{key} to be set to a file whose name contains "
                    f"'eps' (e.g. ..._eps{eps:g}.h5), so that eps=0 caches are never reused for eps!={0}.")
    # [catalog].per_pixel_completeness: use each GW pixel's own completeness curve P_compl(z) (and fR) instead of the
    # event average. [catalog].mth_cut_catalog (mth only): drop galaxies fainter than their pixel's m_thr from p_cat
    # (as icarogw does), so they are not counted both in the catalog term and in the (1-P_compl) background term.
    per_pixel = bool(cat_cfg.get("per_pixel_completeness", False))
    mth_cut = bool(cat_cfg.get("mth_cut_catalog", False))
    if mth_cut and which != "mth":
        raise ValueError("[catalog] mth_cut_catalog=true only makes sense with completeness='mth'.")
    if mth_cut and "mthcut" not in os.path.basename(str(cat_cfg.get("p_cat_cache") or "")):
        raise ValueError("[catalog] mth_cut_catalog=true requires [catalog].p_cat_cache to be a file whose name contains "
                         "'mthcut' (e.g. p_cat_gwtc5_mthcut.h5), so an uncut p_cat is never reused.")
    gal = data.load_galaxy_catalog(gal_path, backend="numpy")
    host_w = None
    if eps != 0.0:
        from CHIMERA.catalog.catalog import host_weights
        if "K_mag" not in gal:
            raise ValueError(f"[catalog] host_weight_eps={eps:g} needs a 'K_mag' column in {gal_path}.")
        h_fid = cosmo_fid.H0 / 100.0
        host_w = host_weights(gal["z"], gal["K_mag"], cosmo_fid,
                              M_star=schechter_kwargs["M_star"] + 5.0 * np.log10(h_fid), eps=eps, kcorr=kcorr)
        print(f"[catalog:{which}] host weights (L/L*)^{eps:g}{' with K-correction' if kcorr else ''}: min/median/max = "
              f"{host_w.min():.3g}/{np.median(host_w):.3g}/{host_w.max():.3g}", flush=True)

    if which == "mask":
        sch = SchechterLF(
            **schechter_kwargs, phi_star=sch_cfg.get("phi_star", 0.0102), h=cosmo_fid.H0 / 100.0,
        )
        rho_theo = sch.number_density if eps == 0.0 else (lambda z, _s=sch, _e=eps: _s.weighted_number_density(z, _e))
        completeness = mask_completeness(
            cosmo_obj=cosmo_fid, rho_gal_theo=rho_theo,
            z_gal=np.asarray(gal["z"]), ra_gal=np.asarray(gal["ra"]), dec_gal=np.asarray(gal["dec"]),
            weights_gal=host_w, per_pixel=per_pixel,
            nmasks=cat_cfg.get("nmasks", 4), nside=cat_cfg.get("nside", 32),
            dir_masks=os.path.join(dir_catalog, cat_cfg["mask_file"]),
            dir_compl=cat_cfg.get("compl_cache_file"),
            z_int_range=z_int_range, z_int_res=cat_cfg.get("z_int_res", 2000),
            # Observed-density histogram resolution for compute_completeness.
            # Default (50) is fine for a narrow z_int_range but becomes ~0.1-wide
            # bins over the full [1e-4, 5.0] range used here, smearing the z<0.1
            # completeness turnover into one flat, deceptively low plateau --
            # see data/completeness_interpolants_*.h5 investigation. Match it to
            # z_int_res (or override explicitly) so low-z structure is resolved.
            Nz_to_bin=cat_cfg.get("Nz_to_bin", cat_cfg.get("z_int_res", 2000)),
        )
    else:
        import healpy as hp
        mth_map = hp.read_map(os.path.join(dir_catalog, cat_cfg["mth_map_file"]), nest=False)
        completeness = mth_completeness(
            mth_map, nside=cat_cfg.get("nside", 128), nest=False,
            **schechter_kwargs,
            z_int_range=z_int_range, z_int_res=cat_cfg.get("z_int_res", 400),
            z_min=z_int_range[0], z_max=z_int_range[1],
            eps=eps,   # (L/L*)^eps-weighted Schechter completeness, consistent with the eps-weighted p_cat
            per_pixel=per_pixel,
        )

    completeness.set_gw_mask_idxs(theta_gw_pix.pixels_opt_nsides, theta_gw_pix.opt_nsides, False)

    mask_gal = None
    if mth_cut:
        if "K_mag" not in gal:
            raise ValueError(f"[catalog] mth_cut_catalog needs a 'K_mag' column in {gal_path}.")
        _pix = hp.ang2pix(int(cat_cfg.get("nside", 128)), np.pi / 2. - np.asarray(gal["dec"]), np.asarray(gal["ra"]), nest=False)
        _mth = np.asarray(mth_map)[_pix]
        mask_gal = np.isfinite(gal["K_mag"]) & (_mth > 0) & (np.asarray(gal["K_mag"]) <= _mth)
        print(f"[catalog:mth] mth_cut_catalog: keeping {int(mask_gal.sum()):,}/{mask_gal.size:,} galaxies with K <= m_thr(pixel)", flush=True)

    p_cat_cache = cat_cfg.get("p_cat_cache")
    if p_cat_cache and os.path.exists(p_cat_cache):
        print(f"[catalog:{which}] loading cached p_cat from {p_cat_cache}", flush=True)
        p_cat, N_gal, P_compl, z_cached = load_p_cat(p_cat_cache)
        check_grids(p_cat_cache, z_cached, z_grids)
        if which == "mth" or per_pixel:
            # P_compl is cheap and cosmology-independent: always take it from the completeness object (per pixel
            # if requested), never from a cache written with another completeness model / averaging.
            P_compl = catalog_P_compl(completeness, z_grids)
    else:
        print(f"[catalog:{which}] precomputing p_cat for {len(theta_gw_pix.dL)} events "
              "(this is the expensive step -- minutes, not seconds)", flush=True)
        p_cat, N_gal, P_compl = precompute_p_cat(
            completeness, cosmo_fid, z_grids, gal_path, theta_gw_pix,
            z_err=cat_cfg.get("z_err", 0.001), weights=host_w, mask_gal=mask_gal,
        )
        if p_cat_cache:
            os.makedirs(os.path.dirname(p_cat_cache) or ".", exist_ok=True)
            save_p_cat(p_cat_cache, p_cat, N_gal, P_compl, z_grids)
            print(f"[catalog:{which}] cached p_cat to {p_cat_cache}", flush=True)

    gal_cat = pixelated_catalog(completeness, p_cat, N_gal, P_compl, z_grids)

    # [catalog].selection_average = "allsky": the selection term (N_exp) uses the all-sky (equal-area, nside `selection_nside`)
    # average of the catalog + background density, s(z) = <fR p_cat + (1-P_compl) p_bkg>, as icarogw's `average=True`, instead of the
    # homogeneous p_bkg. mth completeness only. The curve (fiducial cosmology; H0 dependence (H0_fid/H0)^3 is exact) is cached in
    # [catalog].selection_curve_cache (.npz); its name must carry the same eps/kcorr/mthcut tags as p_cat_cache.
    sel_avg = cat_cfg.get("selection_average", None)
    if sel_avg in (False, "", "none", "None"):
        sel_avg = None
    if sel_avg is not None:
        from CHIMERA.catalog.catalog import allsky_selection_curve, selection_averaged_catalog
        if sel_avg != "allsky":
            raise ValueError(f"[catalog].selection_average must be 'allsky' (or unset), got {sel_avg!r}")
        if which != "mth":
            raise ValueError("[catalog] selection_average='allsky' is implemented for completeness='mth' only.")
        sc = cat_cfg.get("selection_curve_cache")
        if not sc:
            raise ValueError("[catalog] selection_average requires [catalog].selection_curve_cache (an .npz path).")
        scb = os.path.basename(str(sc))
        for tag, on in (("eps", eps != 0.0), ("kcorr", kcorr is not None), ("mthcut", mth_cut)):
            if on and tag not in scb:
                raise ValueError(f"[catalog] selection_curve_cache name must contain {tag!r} (as p_cat_cache), got {scb!r}.")
        meta = dict(eps=eps, kcorr=str(kcorr), mth_cut=bool(mth_cut), nside_sky=int(cat_cfg.get("selection_nside", 32)),
                    H0_fid=float(cosmo_fid.H0))
        if os.path.exists(sc):
            d = np.load(sc, allow_pickle=False)
            bad = [k for k, v in meta.items() if (abs(float(d[k]) - v) > 1e-9 if k in ("eps", "H0_fid") else
                   (str(d[k]) != str(v) if k != "nside_sky" else int(d[k]) != v))]
            if bad:
                raise ValueError(f"[catalog] selection curve {sc} was built with different {bad} -- delete it to rebuild.")
            zc, s_curve = d["z"], d["s"]
            print(f"[catalog:{which}] loaded all-sky selection curve from {sc}", flush=True)
        else:
            print(f"[catalog:{which}] building all-sky selection curve (nside {meta['nside_sky']}; ~1-2 min)", flush=True)
            zc, s_curve, _ = allsky_selection_curve(
                completeness, cosmo_fid, gal_path, weights=host_w, mask_gal=mask_gal, z_err=cat_cfg.get("z_err", 0.001),
                nside_sky=meta["nside_sky"], z_range=z_int_range)
            os.makedirs(os.path.dirname(sc) or ".", exist_ok=True)
            np.savez(sc, z=zc, s=s_curve, **{k: np.asarray(v) for k, v in meta.items()})
            print(f"[catalog:{which}] cached selection curve to {sc}", flush=True)
        gal_cat = selection_averaged_catalog(gal_cat, zc, s_curve, float(cosmo_fid.H0))
    return gal_cat


def setup(cfg):
    """Composed config -> everything needed to evaluate the likelihood."""
    run_cfg = cfg["run"]
    cat_cfg = cfg.get("catalog")
    darksiren = bool(cat_cfg) and cat_cfg.get("enabled", True)

    # `CHIMERA.utils.config` reads CHIMERA_ENABLE_GPU (and friends) at import
    # time to configure JAX, so this must happen strictly before the first
    # `import CHIMERA` anywhere in the process -- hence all CHIMERA/tempest
    # imports are deferred to inside `main()`, after this line.
    os.environ["CHIMERA_ENABLE_GPU"] = str(run_cfg.get("enable_gpu", True))
    os.environ["CHIMERA_USE_x64"] = str(run_cfg.get("use_x64", False))
    if run_cfg.get("chimera_path"):
        # insert(0, ...), not append: this must win over any other CHIMERA
        # already importable (e.g. a stale pip-installed copy elsewhere on
        # sys.path) so the exact checkout this config points at -- with all
        # of its fixes -- is the one actually used at runtime, not silently
        # shadowed by an older one.
        sys.path.insert(0, run_cfg["chimera_path"])

    import jax
    import jax.numpy as jnp
    from CHIMERA import data
    from CHIMERA.cosmo import flrw
    from CHIMERA.rate import madau_dickinson, trunc_madau_dickinson, power_law, trunc_power_law
    from CHIMERA.population import compute_z_grids
    from CHIMERA import population as population_module, selection_function, hyperlikelihood

    from priors import PriorSet, build_priors
    from models import build_mass_spec

    devices = jax.devices()
    print(f"Available devices: {devices}", flush=True)
    mode_str = f"dark siren ({cat_cfg.get('completeness')} completeness)" if darksiren else "spectral siren (no catalog)"
    print(f"Mode: {mode_str}", flush=True)


    dir_data = run_cfg["dir_data"]

    # --- mass model ---------------------------------------------------
    sampler_cfg = cfg.get("sampler", {})
    master_key = jax.random.PRNGKey(sampler_cfg.get("master_key", 0))
    mass_spec = build_mass_spec(cfg["mass"], master_key)
    mass = mass_spec.build_default()

    # --- rate model ---------------------------------------------------
    # [rate].type picks the CHIMERA rate class (defaults to madau_dickinson,
    # the only one earlier configs ever used, so this is fully backward
    # compatible). Within [rate.priors], a plain number (not a {dist=...}
    # table) FIXES that parameter instead of sampling it: it's excluded from
    # the sampled priors and passed straight to the rate class's constructor,
    # which falls back to that class's own `default` dict for anything
    # neither fixed nor sampled here. Fixing a parameter this way needs no
    # other code changes -- `population.update(**hyper_lambdas)` calls
    # `rate.update(**hyper_lambdas)`, which (base_rate_struct.update) only
    # touches keys actually present in `hyper_lambdas`, so a fixed param
    # that was never added to the sampled priors is simply left untouched at
    # whatever value `rate` was constructed with below.
    RATE_REGISTRY = {
        "madau_dickinson": madau_dickinson,
        "trunc_madau_dickinson": trunc_madau_dickinson,
        "power_law": power_law,
        "trunc_power_law": trunc_power_law,
    }
    rate_cfg = cfg.get("rate", {})
    rate_kind = rate_cfg.get("type", "madau_dickinson")
    try:
        RateClass = RATE_REGISTRY[rate_kind]
    except KeyError:
        raise ValueError(f"Unknown [rate] type {rate_kind!r}; supported: {sorted(RATE_REGISTRY)}")

    rate_priors_cfg = rate_cfg.get("priors", {})
    rate_fixed = {k: v for k, v in rate_priors_cfg.items() if not isinstance(v, dict)}
    rate_sampled_cfg = {k: v for k, v in rate_priors_cfg.items() if isinstance(v, dict)}
    if rate_fixed:
        print(f"[rate] {rate_kind}: fixed {rate_fixed}", flush=True)

    # --- priors ---------------------------------------------------
    # H0's prior lives under [cosmo.priors] and the (sampled) rate-shape
    # priors under [rate.priors] -- same nesting pattern as [mass.priors] --
    # merged into one flat dict here since `build_priors`/`PriorSet` don't
    # care which TOML table a prior spec came from.
    cosmo_rate_priors_cfg = {
        **cfg.get("cosmo", {}).get("priors", {}),
        **rate_sampled_cfg,
    }
    cosmo_rate_priors = build_priors(cosmo_rate_priors_cfg)
    mass_priors = mass_spec.priors()
    priors = PriorSet({**cosmo_rate_priors, **mass_priors})
    print(
        f"n_dim = {priors.n_dim}  "
        f"({len(mass_priors)} mass + {len(cosmo_rate_priors)} cosmo/rate)",
        flush=True,
    )

    # --- data ---------------------------------------------------
    # Dark-siren mode needs ra/dec (for sky pixelization); spectral mode
    # doesn't look at them at all.
    pe_params = ["m1det", "m2det", "dL", "ra", "dec"] if darksiren else ["m1det", "m2det", "dL"]
    file_ev = os.path.join(dir_data, run_cfg["pe_file"])
    pe_gw = data.load_gw_pe_samples(file_ev, parameters=pe_params, return_struct=True)
    pe_prior = jnp.load(os.path.join(dir_data, run_cfg["pe_prior_file"]))
    pe_gw = pe_gw.update(pe_prior=pe_prior)

    file_inj = os.path.join(dir_data, run_cfg["inj_file"])
    with h5py.File(file_inj) as f_inj:
        Ngen = float(f_inj.attrs["Ngen"])
        Tobs = float(f_inj.attrs["Tobs"])
    theta_inj_det = data.load_injection_data(
        file_inj, snr_cut=None,
        key_mapping={"snr": "snr", "log_pdraw": "log_pdraw"},
        frame="detector",
    )
    sel_fcn = selection_function(theta_inj_det, N_inj=Ngen)

    # --- population / hyperlikelihood ---------------------------------------------------
    cosmo_cfg = cfg.get("cosmo", {})
    cosmo = flrw(
        H0=cosmo_cfg.get("H0_fiducial", 67.9),
        Om0=cosmo_cfg.get("Om0", 0.3065),
        z_max=cosmo_cfg.get("z_max", 5.0),
    )
    rate = RateClass(**rate_fixed)
    hl_cfg = cfg.get("hyperlikelihood", {})

    if darksiren:
        pix_cfg = cat_cfg.get("pixelization", {})
        theta_gw_det = pixelize_or_load_gw_catalog(
            data, pe_gw, pix_cfg,
            cache_prefix=cat_cfg.get("gw_pixel_cache_prefix"),
            nest=False,
        )
        # ALWAYS (re)attach the real PE prior from `pe_prior_file`, whatever the
        # cache holds. A cache written by an older regen_pixelized_catalog.py
        # stored pe_prior == 1 for every sample, which silently drops the
        # PE-prior division from the dark-siren likelihood and biases H0 by
        # ~5 km/s/Mpc (found 2026-11-10: median 69.5 with the stale cache vs
        # 74.0 with the real prior, same p_cat). The cache is therefore only
        # trusted for the pixel geometry, never for the prior.
        _cached_prior = np.asarray(theta_gw_det.pe_prior)
        if not np.allclose(_cached_prior, np.asarray(pe_prior), rtol=1e-4):
            print("[catalog] WARNING: pe_prior in the pixelized-GW cache differs from "
                  f"{run_cfg['pe_prior_file']} (cache range {_cached_prior.min():.3g}-"
                  f"{_cached_prior.max():.3g}); overriding with the real PE prior.", flush=True)
        theta_gw_det = theta_gw_det.update(pe_prior=pe_prior)
        z_grids_res = hl_cfg.get("z_grids_res", 300)
        h0_lo, h0_hi = cat_cfg.get("h0_grid_range") or _h0_prior_range(cosmo_rate_priors_cfg)
        # NOTE: z_conf_range must reach compute_z_grids with its original type
        # (a `list` of two percentiles, or a bare `Number` of sigma) -- it
        # dispatches on isinstance(z_conf_range, list) vs isinstance(...,
        # Number). Wrapping it in np.array(...), as this used to do, makes it
        # neither a list nor a Number, so it silently fell through to the
        # (very wide) unconditional default of [0.5*dL_min, 2*dL_max] instead
        # -- i.e. the [catalog] z_conf_range setting was never actually
        # applied. Pass the config value through unwrapped so a 2-element
        # list gives percentile bounds and a scalar gives a sigma-width.
        z_conf_range_cfg = cat_cfg.get("z_conf_range", [0.1, 99.9])
        # log_z_grid_kde: makes the hyperlikelihood's FFT-based KDE ('*-fft'
        # kind_kde options) evaluate internally on an auxiliary grid uniform
        # in log(z) (same [z_min, z_max] domain as this event's z_grids,
        # interpolated back before returning), fixing a kernel-under-
        # resolution pathology that otherwise appears at low-H0/steep-rate
        # corners of parameter space (see nexp_bias_investigation.md).
        # Defaults to False (today's exact behavior). Does NOT change
        # z_grids/compute_z_grids, p_cat, P_compl, or the on-disk cache --
        # spectral-siren runs (which never reach this branch) and dark-siren
        # runs with an existing p_cat_cache are both unaffected and need no
        # cache regeneration to turn this on.
        #
        # NOTE: compute_z_grids(log_grid=True) below (a separate, OFF-by-
        # default knob, not wired to [catalog].log_z_grid_kde) builds z_grids
        # itself uniform in log(z), for anyone experimenting with ALSO
        # resolving p_cat on a log grid per nexp_bias_investigation.md. That
        # was tried and found to REGRESS the corner-rejection test (even with
        # the trusted dense 'single-1d-standard' KDE): ~91% of this
        # pipeline's events have z_grids[:,0] == 0 exactly, so a naive log
        # floor forces the grid to span 5-7 decades, starving the
        # astrophysically relevant z~0.01-1 band of points. Left unused here
        # pending a less naive low-z floor; do not enable without revisiting
        # that investigation.
        log_z_grid_kde = cat_cfg.get("log_z_grid_kde", False)
        z_grids = compute_z_grids(
            cosmo, pe_gw, cosmo_prior={"H0": [h0_lo, h0_hi]},
            z_int_res=z_grids_res, z_conf_range=z_conf_range_cfg,
        )
        gal_cat = build_galaxy_catalog(cat_cfg, cosmo, theta_gw_det, z_grids)
        default_kind_kde = "single-1d-fft"
    else:
        theta_gw_det = pe_gw
        gal_cat = None
        default_kind_kde = "fft"
        log_z_grid_kde = False

    population = population_module(cosmo, mass, rate, gal_cat=gal_cat, scale_free=True, Tobs=Tobs, R0=1)

    hyperlike = hyperlikelihood(
        theta_gw_det=theta_gw_det,
        population=population,
        z_grids_res=hl_cfg.get("z_grids_res", 300),
        selection_function=sel_fcn,
        pe_neff=hl_cfg.get("pe_neff", 2.0),
        # full-weight (mass x catalog/rate z-prior) PE Neff cut, like icarogw neffPE (~2x icarogw threshold for 4096 vs 2048 samples)
        pe_neff_full=hl_cfg.get("pe_neff_full", None),
        inj_neff=hl_cfg.get("inj_neff", None),
        kind_kde=hl_cfg.get("kind_kde", default_kind_kde),
        kernel=hl_cfg.get("kernel", "epan"),
        kde_bw=hl_cfg.get("kde_bw", None),
        log_z_grid_kde=log_z_grid_kde,
    )

    check_names(priors, mass_spec, cosmo, mass, rate)

    def log_likelihood(params):
        raw = dict(zip(priors.params_keys, params))
        hyperparams = mass_spec.unpack(raw)
        log_like_evs, N_exp, neff_inj, log_like = hyperlike.compute_all(**hyperparams)
        return log_like, log_like_evs, N_exp, neff_inj

    return dict(cfg=cfg, run_cfg=run_cfg, cat_cfg=cat_cfg, darksiren=darksiren, rate_kind=rate_kind,
                rate_fixed=rate_fixed, priors=priors, mass_spec=mass_spec, hyperlike=hyperlike,
                log_likelihood=log_likelihood)


def evaluate(s, args):
    priors, log_likelihood = s["priors"], s["log_likelihood"]
    dir_chain, chain_label = s["run_cfg"]["dir_chain"], s["run_cfg"]["chain_label"]
    os.makedirs(dir_chain, exist_ok=True)
    pts = np.load(args.eval_points)
    miss = [k for k in priors.params_keys if k not in pts.files]
    if miss: raise KeyError(f"points file lacks sampled parameters: {miss}")
    npts = len(pts[priors.params_keys[0]]); LE, NE, NI, LL = [], [], [], []
    for i in range(npts):
        r = log_likelihood([float(pts[k][i]) for k in priors.params_keys])
        ll, le, ne, ni = r[0], r[1], r[2], r[3]
        LE.append(np.asarray(le)); NE.append(float(ne)); NI.append(float(ni)); LL.append(float(ll))
        print(f"point {i+1}/{npts}  H0={float(pts['H0'][i]):6.1f}  logL={LL[-1]:.3f}  N_exp={NE[-1]:.4g}  Neff_inj={NI[-1]:.0f}", flush=True)
    out_pts = os.path.join(dir_chain, f"{chain_label}_points.npz")
    np.savez(out_pts, le=np.array(LE), Nexp=np.array(NE), neff_inj=np.array(NI), loglike=np.array(LL),
             **{k: np.asarray(pts[k]) for k in priors.params_keys})
    print("wrote", out_pts)


def scan_h0(s, medians, lo=20.0, hi=140.0, n=49):
    """Likelihood on an H0 grid, other hyperparameters fixed. Returns (H0, lnL, summary)."""
    with open(medians) as f:
        med = json.load(f)
    missing = [k for k in s["priors"].params_keys if k not in med and k != "H0"]
    if missing:
        raise ValueError(f"{medians} lacks: {missing}")
    H = np.linspace(lo, hi, n)
    L = np.array([float(s["hyperlike"].compute_all(**s["mass_spec"].unpack(
        {**{k: med[k] for k in s["priors"].params_keys if k != "H0"}, "H0": float(h)}))[3]) for h in H])
    if not np.isfinite(L).any():
        raise RuntimeError("the likelihood is not finite anywhere on the H0 grid")
    p = np.where(np.isfinite(L), np.exp(L - np.nanmax(L)), 0.0)
    c = np.r_[0, np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(H))]
    c /= c[-1]
    q16, q50, q84 = np.interp([.16, .5, .84], c, H)
    summary = dict(mode=float(H[np.nanargmax(L)]), median=float(q50), q16=float(q16), q84=float(q84))
    return H, L, summary


def sample(s, args):
    import xarray as xr
    import arviz as az
    import tempest as tp
    cfg, run_cfg, cat_cfg = s["cfg"], s["run_cfg"], s["cat_cfg"]
    priors, log_likelihood, darksiren = s["priors"], s["log_likelihood"], s["darksiren"]
    rate_kind, rate_fixed = s["rate_kind"], s["rate_fixed"]
    sampler_cfg = cfg.get("sampler", {})
    n_particles = sampler_cfg.get("n_particles", 256)
    n_steps = sampler_cfg.get("n_steps", 5)
    n_total = sampler_cfg.get("n_total", 4096)
    prng_key = sampler_cfg.get("prng_key", 0)
    resample = sampler_cfg.get("resample", "syst")
    restart = args.restart or sampler_cfg.get("restart", False)
    dir_chain, chain_label = run_cfg["dir_chain"], run_cfg["chain_label"]
    os.makedirs(dir_chain, exist_ok=True)
    with open(os.path.join(dir_chain, f"{chain_label}_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    # --- sampler ---------------------------------------------------
    sampler = tp.Sampler(
        prior_transform=priors.prior_transform,
        log_likelihood=log_likelihood,
        n_dim=priors.n_dim,
        n_particles=n_particles,
        n_steps=n_steps,
        resample=resample,
        random_state=prng_key,
        output_dir=dir_chain,
        output_label=chain_label,
    )

    latest_state = resolve_latest_state(dir_chain, chain_label) if restart else None
    if restart:
        print("restarting from", latest_state if latest_state else "(no checkpoint found -- starting fresh)")

    sampler.run(n_total=n_total, save_every=1, resume_state_path=latest_state)

    # --- save ---------------------------------------------------
    samples, weights, logl, blobs = sampler.posterior(resample=True, return_blobs=True)
    samples_dict = {k: samples[:, i] for i, k in enumerate(priors.params_keys)}
    log_like_evs_blob, N_exp_blob, neff_inj_blob = blobs[:, 0], blobs[:, 1], blobs[:, 2]
    logZ, logZerr = sampler.evidence()

    n_chains, n_draws = 1, len(samples)
    n_events = np.stack(log_like_evs_blob).shape[-1]
    posterior_ds = xr.Dataset(
        {k: (["chain", "draw"], v.reshape(n_chains, n_draws)) for k, v in samples_dict.items()}
    )
    sample_stats_ds = xr.Dataset({
        "log_likelihood": (["chain", "draw"], logl.reshape(n_chains, n_draws)),
        "weights": (["chain", "draw"], weights.reshape(n_chains, n_draws)),
        "log_like_evs": (["chain", "draw", "event"], np.stack(log_like_evs_blob).reshape(n_chains, n_draws, n_events)),
        "N_exp": (["chain", "draw"], np.asarray(N_exp_blob).reshape(n_chains, n_draws)),
        "Neff_inj": (["chain", "draw"], np.asarray(neff_inj_blob).reshape(n_chains, n_draws)),
    })
    idata = az.InferenceData(posterior=posterior_ds, sample_stats=sample_stats_ds)
    idata.attrs["log_evidence"] = float(logZ)
    idata.attrs["log_evidence_err"] = "none" if logZerr is None else float(logZerr)
    idata.attrs["mode"] = "darksiren" if darksiren else "spectral"
    if darksiren:
        idata.attrs["catalog_completeness"] = cat_cfg.get("completeness")
    idata.attrs["rate_type"] = rate_kind
    if rate_fixed:
        idata.attrs["rate_fixed"] = json.dumps(rate_fixed)
    out_nc = os.path.join(dir_chain, f"{chain_label}_final.nc")
    idata.to_netcdf(out_nc)
    print(f"logZ = {logZ}  logZerr = {logZerr}")
    print(f"Wrote {out_nc}")


def main(argv=None):
    args = parse_args(argv)
    if args.list:
        for group, names in config_layers.available().items():
            print(f"{group:8s} {' '.join(names)}")
        return
    cfg = config_layers.load(args.layers, args.sets)
    if args.print_config:
        print(json.dumps(cfg, indent=1))
        return
    s = setup(cfg)
    if args.eval_points:
        evaluate(s, args)
    elif args.scan:
        if not args.medians:
            raise SystemExit("--scan needs --medians <json>")
        lo, hi, n = args.h0.split(",")
        H, L, summary = scan_h0(s, args.medians, float(lo), float(hi), int(n))
        out = os.path.join(cfg["run"]["dir_chain"], f"{cfg['run']['chain_label']}_h0scan.npz")
        os.makedirs(cfg["run"]["dir_chain"], exist_ok=True)
        np.savez(out, H0=H, loglike=L)
        print("H0 scan:", json.dumps(summary), "->", out)
    else:
        sample(s, args)


if __name__ == "__main__":
    main()
