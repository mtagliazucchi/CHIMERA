"""Compose a run configuration from layers in configs/ (see README.md).

    load(["laptop", "gwtc6", "mth", "cmap", "bpl3p"], sets=["sampler.n_total=1024"])

The order of the names does not matter: layers are applied by group
(base, site, events, mode, map, weights, mass, opt), then `--set` overrides.
A name ending in .toml is read as an extra file and applied after the groups.
"""
from __future__ import annotations

import os
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = os.path.join(HERE, "configs")
REPO = os.path.dirname(HERE)
GROUPS = ["site", "events", "mode", "map", "weights", "mass", "opt"]

# keys that run.py actually reads: a typo anywhere here would be silently ignored, so it is an error
KNOWN = {
    "run": {"chain_label", "enable_gpu", "use_x64", "chimera_path", "dir_data", "dir_chain", "pe_file", "pe_prior_file", "inj_file"},
    "sampler": {"n_particles", "n_steps", "n_total", "prng_key", "resample", "restart", "master_key"},
    "cosmo": {"H0_fiducial", "Om0", "z_max", "priors"},
    "rate": {"type", "priors"},
    "hyperlikelihood": {"z_grids_res", "pe_neff", "pe_neff_full", "inj_neff", "kind_kde", "kernel", "kde_bw"},
    "catalog": {"enabled", "completeness", "log_z_grid_kde", "dir_catalog", "dir_data", "galaxy_catalog_file", "mask_file",
                "compl_cache_file", "nmasks", "nside", "z_int_range", "z_int_res", "Nz_to_bin", "z_err", "z_conf_range",
                "h0_grid_range", "p_cat_cache", "gw_pixel_cache_prefix", "schechter", "pixelization", "mth_map_file",
                "mth_cut_catalog", "per_pixel_completeness", "selection_average", "selection_nside",
                "selection_curve_cache", "host_weight_eps", "host_weight_kcorr"},
}


def available():
    """{group: [layer names]}"""
    return {g: sorted(f[:-5] for f in os.listdir(os.path.join(CONFIGS, g)) if f.endswith(".toml")) for g in GROUPS}


def _merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and "dist" not in v and isinstance(dst.get(k), dict) and "dist" not in dst[k]:
            _merge(dst[k], v)
        else:
            dst[k] = v


def _read(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def _fill(obj, names):
    if isinstance(obj, str):
        for k, v in names.items():
            obj = obj.replace("{" + k + "}", v)
        return obj
    if isinstance(obj, dict):
        return {k: _fill(v, names) for k, v in obj.items()}
    return obj


def _set(cfg, item):
    key, _, text = item.partition("=")
    if not _:
        raise ValueError(f"--set expects key=value, got {item!r}")
    try:
        value = tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        value = text                      # bare string
    *parents, last = key.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[last] = value


def load(layers, sets=()):
    index = {}
    for g, names in available().items():
        for n in names:
            index[n] = g
    chosen, extra = {}, []
    for name in layers:
        if name.endswith(".toml"):
            extra.append(name)
            continue
        if name not in index:
            raise ValueError(f"unknown layer {name!r}. Available: {available()}")
        chosen.setdefault(index[name], []).append(name)
    for g, names in chosen.items():
        if g != "opt" and len(names) > 1:
            raise ValueError(f"pick one layer of group {g!r}, got {names}")
    cfg = _read(os.path.join(CONFIGS, "base.toml"))
    for g in GROUPS:
        for n in chosen.get(g, []):
            _merge(cfg, _read(os.path.join(CONFIGS, g, n + ".toml")))
    for path in extra:
        _merge(cfg, _read(path))
    for item in sets:
        _set(cfg, item)

    for section, keys in KNOWN.items():
        unknown = set(cfg.get(section, {})) - keys
        if unknown:
            raise ValueError(f"unknown key(s) in [{section}]: {sorted(unknown)}")
    cat = cfg.get("catalog")
    if cat is not None and "completeness" not in cat:
        raise ValueError("a map/weights/pp layer (or catalog.* override) needs mode 'mask' or 'mth'")
    if cat is not None and cat.get("completeness") != "mth" and chosen.get("map"):
        raise ValueError("a map layer needs mode 'mth'")

    missing = [g for g, ok in (("site", "site" in cfg or "dir_data" in cfg["run"]), ("events", "pe_file" in cfg["run"]),
                               ("mode", "kind_kde" in cfg["hyperlikelihood"]), ("mass", "mass" in cfg)) if not ok]
    if missing:
        raise ValueError(f"missing layer of group(s) {missing}. Available: {available()}")

    site = cfg.pop("site", {})
    tags = cfg.pop("tags", {})
    names = {**{k: str(v) for k, v in site.items()}, **tags}
    run = cfg["run"]
    run.setdefault("dir_data", site.get("data_dir", ""))
    run.setdefault("dir_chain", site.get("chain_dir", ""))
    run.setdefault("chimera_path", REPO)
    return _fill(cfg, names)
