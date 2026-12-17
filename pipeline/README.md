# pipeline: run CHIMERA on real data

Core of `gwtc-dark-sirens/scripts`, with the near-duplicate TOMLs replaced by layers. Data, caches and chains stay
outside the repo (paths in `configs/site/`).

## Environment
`pipeline/pyproject.toml` is a small uv project (CHIMERA, `../../KDExpress`, `../../tempest`, all editable):
`uv run --project pipeline python pipeline/run.py ...`. The first run creates `pipeline/.venv`, starting from
the versions locked in the shared `gw` env. GPU: `uv sync --project pipeline --group gpu`.
`gw` env still works too.

## Run
```
python run.py --list                                        # available layers
python run.py laptop gwtc6 spectral bpl2p                   # spectral sirens
python run.py laptop gwtc6 mask bpl2p                       # dark sirens, mask completeness
python run.py laptop gwtc6 mth cmap bpl3p eps1_kcorr        # dark sirens, m_thr completeness
```
Add `--restart`, `--print-config`, or `--set key=value` (e.g. `--set sampler.n_total=1024 --set run.enable_gpu=false`).
Layer order does not matter. Each chain gets a `<label>_config.json` with the full composed config.

Fixed points instead of sampling: `--eval_points pts.npz`, or `--scan --medians med.json [--h0 20,140,49]`.

## Layers
| group | pick | what |
|---|---|---|
| site | `laptop`, `leonardo` | data and chain folders |
| events | `gwtc5`, `gwtc6` | PE, PE prior, injections |
| mode | `spectral`, `mask`, `mth` | `mask`/`mth` add the catalog |
| map | `cmap`, `icmap` (optional, `mth`) | other m_thr map, per-pixel completeness |
| weights | `eps1`, `eps1_kcorr` (optional) | luminosity-weighted hosts (`eps1` for mask, `eps1_kcorr` for mth, as used so far) |
| mass | `bpl2p`, `bpl3p`, `bpl3p_wide`, `valley_weibull[_wide]`, `valley_gamma`, `nn_density`, `bspline2d`, `rf_joint`, `rf_paired` | model, priors, sampler size |
| opt | `pp`, `z5` | per-pixel completeness; old z_max=5 setup |

The old GWTC-5 spectral configs for bpl3p and valley_weibull correspond to the `_wide` priors plus `z5`.

## Caches (dark sirens)
```
python build_caches.py laptop gwtc6 mth cmap bpl3p               # moves old caches aside, rebuilds
python build_caches.py laptop gwtc6 mask bpl2p --dry-run
python build_caches.py laptop gwtc6 mask bpl2p --reuse-catalog-caches     # new events, same masks/interpolants
```
Caches do not depend on the mass model. Without `--reuse-catalog-caches`, a mask rebuild moves the masks that the
other events' `p_cat` files were built with.

## Checks
`python smoke.py` runs spectral, mask, mask+eps1, mth and mth+cmap on synthetic data (CPU, a few minutes).

## Differences from gwtc-dark-sirens/scripts
The likelihood setup is the same code: on synthetic data old and new `run.py` gave identical numbers in all five modes.
Added, on purpose:
- a cached `p_cat` whose `z_grids` differ from the current ones is an error (it used to be used silently);
- sampled names unknown to cosmo/mass/rate, and unknown config keys, are errors;
- `build_caches.py` also moves the all-sky selection curve aside (it used to be reused);
- `chimera_path` defaults to this repo.

## Other scripts (`preprocessing/`)
`build_glade_catalog.py` (GLADE+ -> flat catalog), `build_mth_map.py` (CHIMERA m_thr map), `make_points.py` (points
for comparison with icarogw).

Not here yet: Leonardo sync and SLURM scripts (still in `gwtc-dark-sirens/scripts`); notebooks, icarogw runs and
post-processing stay there.
