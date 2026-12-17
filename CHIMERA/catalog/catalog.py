import equinox as eqx
from typing import Optional, Dict, Tuple, Union
from numbers import Number
import numpy as np
import jax
import jax.numpy as jnp
import h5py

from ..utils.config import logger
from ..utils import angles
from ..population.cosmo import dVcdz_at_z, dL_at_z
from .completeness import mask_completeness
from ..data import theta_pe_det, load_galaxy_catalog

__all__ = [
    "empty_catalog",
    "pixelated_catalog",
    "precompute_p_cat",
    "save_p_cat",
    "load_p_cat",
    "allsky_selection_curve",
    "selection_averaged_catalog",
]

# `[catalog] z_err` sentinel strings (case-insensitive) meaning "use the
# catalog's own per-galaxy z_err only, with no z_err*(1+z) flat fallback" --
# see `precompute_p_cat`.
Z_ERR_CATALOG_ONLY_SENTINELS = {"none", "catalog", "catalog_only", "off"}

#####################################
# EMPTY CATALOG FOR SPECTRAL SIRENS #
#####################################

class empty_catalog(object):
  """A class to handle the computation of the probability of having a galaxy at z
  in the case of an empty galaxy catalog.

  Args:
    p_bkg: Callable ``(cosmo, z) -> jnp.ndarray`` giving the background redshift
        distribution. Pass ``"dVdz"`` (default) to use the comoving volume element.
  """
  def __init__(self, p_bkg="dVdz"):
    self.p_cat   = 0.
    self.N_gal   = 0.
    self.P_compl = 0.
    self.p_bkg   = dVcdz_at_z if p_bkg == "dVdz" else p_bkg

  def p_gal(self, cosmo_lambdas: eqx.Module, z: jnp.ndarray):
    """Compute the ``p_gal`` term over the given redshift grids."""
    return self.p_bkg(cosmo_lambdas, z)


############################
# PIXELATED GALAXY CATALOG #
############################

class pixelated_catalog(object):
  r"""Galaxy catalog for dark-siren cosmology with a pixelated sky localization.

  The class is a thin runtime container: it holds precomputed arrays (``p_cat``,
  ``N_gal``, ``P_compl``) together with the completeness object needed to evaluate
  ``p_bkg`` and ``fR`` at each MCMC step.  All heavy, one-time computation is
  deliberately kept outside this class in the standalone :func:`precompute_p_cat`
  function, which can be called once, saved with :func:`save_p_cat`, and reloaded
  with :func:`load_p_cat`.

  Args:
    completeness (object): A CHIMERA completeness object (e.g. ``mask_completeness``,
        ``dVdz_completeness``).  Must expose ``.p_bkg(cosmo, z, distances=None)``,
        ``.fR(cosmo)``, and ``.P_compl(zgrids)``.
    p_cat (jnp.ndarray): Precomputed galaxy-catalog term, shape ``(Nev, Npix, Nz)``.
        Padded pixels are flagged with ``-100``.
    N_gal (jnp.ndarray): Number of galaxies contributing to each event, shape ``(Nev,)``.
    P_compl (jnp.ndarray): Completeness evaluated on the analysis redshift grids,
        shape ``(Nev, 1, Nz)`` (event-averaged, broadcast over the pixel axis) or ``(Nev, Npix, Nz)`` (per-pixel completeness).

  Typical usage::

    # --- one-time setup (run once, then save) ---
    p_cat, N_gal, P_compl = precompute_p_cat(
        completeness, cosmo, z_grids, fname_data_gal, gw_pe_det_pixelated,
        z_err=0.001,
    )
    save_p_cat("galcat.h5", p_cat, N_gal, P_compl)

    # --- every run ---
    p_cat, N_gal, P_compl = load_p_cat("galcat.h5")
    gal_cat = pixelated_catalog(completeness, p_cat, N_gal, P_compl)
  """

  def __init__(self,
               completeness: object,
               p_cat:   jnp.ndarray,
               N_gal:   jnp.ndarray,
               P_compl: jnp.ndarray,
               z_grids: jnp.ndarray 
               ):
    self.completeness = completeness
    self.p_bkg  = self.completeness.p_bkg
    self.fR     = self.completeness.fR
    self.p_cat  = p_cat
    self.N_gal  = N_gal
    self.P_compl = P_compl
    self.z_grids = z_grids

  def p_gal(self,
            cosmo_lambdas: eqx.Module,
            z:  jnp.ndarray,
            dL: Optional[jnp.ndarray] = None,
            ) -> jnp.ndarray:
    """Evaluate the galaxy probability on the analysis redshift grids.

    Args:
      cosmo_lambdas: Cosmological parameters for this MCMC step.
      z (jnp.ndarray): Per-event redshift grids, shape ``(Nev, Nz)``.
      dL (jnp.ndarray, optional): Luminosity-distance grids. Forwarded to
          ``p_bkg``; unused by the built-in completeness models but available
          for custom implementations.

    Returns:
      jnp.ndarray: Shape ``(Nev, Npix, Nz)``.  Padded pixels retain the
          ``-100`` sentinel value.
    """
    fR    = jnp.atleast_3d(self.fR(cosmo_lambdas))               # (Nev, Npix, 1)
    p_bkg = self.p_bkg(cosmo_lambdas, z, dL)[:, jnp.newaxis, :]  # (Nev, 1,    Nz)
    p_gal = fR * self.p_cat + (1. - self.P_compl) * p_bkg
    return jnp.where(self.p_cat != -100., p_gal, -100.)


def host_weights(z, mag, cosmo, M_star, eps=1.0, z_floor=1e-4, kcorr=None):
  r"""Per-galaxy host-probability weights :math:`w_j = (L_j / L_*)^{\epsilon}` (gwcosmo/icarogw convention).

  ``eps = 0`` gives uniform (number) weighting -- the pipeline default, for which ``None`` should be passed instead
  of weights -- and ``eps = 1`` luminosity weighting (host probability proportional to the galaxy's luminosity in the
  catalog band). The luminosity is obtained from the apparent magnitude ``mag`` and the redshift ``z`` in the
  fiducial ``cosmo`` (no K-correction by default, as in :class:`CHIMERA.catalog.completeness.mth_completeness`; see
  ``kcorr`` to include it as icarogw/gwcosmo do in the line-of-sight prior), and expressed
  in units of ``L_*``, where ``M_star`` is the characteristic magnitude shifted to that cosmology
  (``M_star_h1 + 5 log10(h)``, the same shift ``schechter_mags`` applies). Use the *same* ``cosmo``/``M_star`` as the
  :class:`CHIMERA.utils.mags.SchechterLF` whose ``weighted_number_density(eps)`` is the completeness reference.
  Only ratios of weights matter for p_cat (normalized per pixel), the absolute scale matters for the completeness.

  Args:
    z (array): galaxy redshifts; clipped below at ``z_floor`` (the luminosity distance vanishes at z=0).
    mag (array): apparent magnitudes (e.g. ``K_mag``).
    cosmo (eqx.Module): fiducial cosmology (``dL_at_z`` is in Gpc).
    M_star (float): characteristic absolute magnitude at this cosmology's h, i.e. ``M_star_h1 + 5*log10(h)``.
    eps (float): host-weight exponent.
    kcorr (str or None): ``None`` (default) = no K-correction. ``"K"`` = the K_s-band correction used by icarogw's ``kcorr``
        class for GLADE+ ('K-glade+'; Cole et al. 2001), K(z) = -6 log10(1+z) (z capped at 0.3, as intended there), applied as
        M_abs = m - mu(z) - K(z); luminosities, hence weights, are then smaller by (1+z)^(-2.4*eps) with respect to no
        K-correction. It only changes the *relative* weights of galaxies at different z (eps != 0), i.e. the shape of p_cat(z).
        It is NOT applied to the completeness threshold (icarogw's gwcosmo class uses K=0 there too).

  Returns:
    np.ndarray (float64) of weights, same shape as ``z``.
  """
  z = np.maximum(np.asarray(z, dtype=np.float64), z_floor)
  dL_Mpc = 1e3 * np.asarray(dL_at_z(cosmo, jnp.asarray(z)), dtype=np.float64)
  M_abs = np.asarray(mag, dtype=np.float64) - 25. - 5. * np.log10(dL_Mpc)
  if kcorr is not None:
    if str(kcorr).upper() != "K":
      raise ValueError(f"host_weights: kcorr must be None or 'K', got {kcorr!r}")
    M_abs = M_abs + 6. * np.log10(1. + np.minimum(z, 0.3))     # M = m - mu - K(z), K(z) = -6 log10(1+z)
  return np.power(10., 0.4 * eps * (M_star - M_abs))


######################################
# STANDALONE PRECOMPUTATION / I/O    #
######################################

def catalog_P_compl(completeness, z_grids):
  """P_compl array to pair with ``p_cat``: per GW pixel, shape (Nev, Npix, Nz), if the completeness object was
  built with ``per_pixel=True`` (it then exposes ``P_compl_pixels``); otherwise the event-averaged (Nev, 1, Nz)."""
  if getattr(completeness, "per_pixel", False):
    return completeness.P_compl_pixels(z_grids)
  return completeness.P_compl(z_grids)[:, jnp.newaxis, :]


def precompute_p_cat(
    completeness: object,
    cosmo: eqx.Module,
    z_grids: jnp.ndarray,
    fname_data_gal: str,
    data_gw_pixelated: theta_pe_det,
    z_err: Union[Number, str] = 1,
    weights: Optional[jnp.ndarray] = None,
    mask_gal=None,
    sumgauss: str = "dVdz",
    reshuffle: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Compute the ``p_cat``, ``N_gal``, and ``P_compl`` arrays.

  This is the expensive, one-time step that should be run once and then persisted
  with :func:`save_p_cat`.  The resulting arrays are everything that
  :class:`pixelated_catalog` needs beyond the completeness object itself.

  Args:
    completeness: A CHIMERA completeness object exposing ``.p_bkg`` and ``.P_compl``.
    cosmo (eqx.Module): Cosmology object (used to normalise galaxy redshift kernels).
    z_grids (jnp.ndarray): Per-event redshift grids, shape ``(Nev, Nz)``.
    fname_data_gal (str): Path to the galaxy catalog HDF5 file.
    data_gw_pixelated (theta_pe_det): Pixelated GW data structure.
    z_err (Number or str): Fallback fractional redshift error, applied as
        ``z_err * (1 + z)`` -- used only for galaxies that don't have their
        own per-galaxy uncertainty. If ``fname_data_gal`` provides a
        ``'z_err'`` column (as `load_galaxy_catalog` passes through when
        present, e.g. for GLADE+ catalogs built by
        ``preprocessing/build_glade_catalog.py``), that per-galaxy value is
        used wherever it is finite and positive instead -- *unless* `z_err`
        is one of the sentinel strings in `Z_ERR_CATALOG_ONLY_SENTINELS`
        (``"none"``/``"catalog"``/``"catalog_only"``/``"off"``,
        case-insensitive), which disables the flat fallback entirely and
        requires every galaxy to have a real per-galaxy value (raising a
        ``ValueError`` naming how many don't, rather than silently filling
        them in).
    weights (jnp.ndarray, optional): Per-galaxy weights.
    mask_gal (array-like, optional): Boolean mask to apply to the galaxy catalog.
    sumgauss (str): Galaxy kernel: ``"dVdz"`` (default) or ``"pbkg"``.
    reshuffle (bool): If True, perturb galaxy redshifts by their per-galaxy errors.

  Each galaxy kernel ``N(z; z_j, sigma_j) * f(z)`` (``f`` = dVc/dz or p_bkg) is normalized by its
  exact integral ``int N * f dz``, evaluated by local quadrature on a fine grid spanning
  ``z_j +/- 5 sigma_j`` (clipped at z=0), so every galaxy kernel integrates to 1 by construction.

  Returns:
    Tuple ``(p_cat, N_gal, P_compl)``:
      - ``p_cat``   – shape ``(Nev, Npix, Nz)``; padded pixels flagged ``-100``.
      - ``N_gal``   – shape ``(Nev,)``.
      - ``P_compl`` – shape ``(Nev, 1, Nz)``.
  """
  # ---- load & prepare galaxy data (numpy throughout for speed) ---------------
  data_gal = load_galaxy_catalog(fname_data_gal, backend='numpy')
  data_gal['w'] = weights if weights is not None else np.ones_like(data_gal['z'])

  # `z_err` is normally a float (the `z_err*(1+z)` fallback width for
  # galaxies without their own per-galaxy uncertainty). It can also be one of
  # a few sentinel strings -- "none" / "catalog" / "catalog_only" / "off"
  # (case-insensitive) -- meaning "use the catalog's own per-galaxy z_err
  # only, with no flat fallback"; this requires every surviving galaxy to
  # have a real per-galaxy value, and raises a clear error otherwise, rather
  # than the opaque `UFuncTypeError` that came from passing a non-numeric
  # TOML string straight into `z_err * (1. + data_gal['z'])` below.
  z_err_catalog_only = isinstance(z_err, str) and z_err.strip().lower() in Z_ERR_CATALOG_ONLY_SENTINELS
  if isinstance(z_err, str) and not z_err_catalog_only:
    raise ValueError(
      f"[catalog] z_err={z_err!r} is not a number and is not one of the "
      f"recognized sentinels for 'use the catalog's own z_err only, no "
      f"flat fallback' ({sorted(Z_ERR_CATALOG_ONLY_SENTINELS)}, "
      "case-insensitive). Set z_err to a float (e.g. 0.001) for the "
      "z_err*(1+z) fallback, or to one of those sentinels to require a "
      "real per-galaxy z_err for every galaxy."
    )
  fallback_z_err = None if z_err_catalog_only else z_err * (1. + data_gal['z'])

  if 'z_err' in data_gal:
    # Per-galaxy value from the catalog file (e.g. GLADE+ col 32, see
    # `load_galaxy_catalog`), wherever it's finite and positive; the flat
    # `z_err * (1+z)` TOML setting is only a fallback for galaxies missing
    # one -- NOT applied to every galaxy regardless of whether the catalog
    # already gives a real per-galaxy measurement (the previous behaviour).
    per_gal_err = np.asarray(data_gal['z_err'], dtype=float)
    has_real_err = np.isfinite(per_gal_err) & (per_gal_err > 0)
    n_missing = int(np.sum(~has_real_err))
    if fallback_z_err is None:
      if n_missing > 0:
        raise ValueError(
          f"[catalog] z_err={z_err!r} requires every galaxy to have a real "
          f"per-galaxy z_err, but {n_missing:,}/{len(has_real_err):,} "
          "galaxies in the catalog are missing one (non-finite or <= 0). "
          "Fix/filter the catalog, or set [catalog] z_err to a float to "
          "fall back to z_err*(1+z) for those galaxies."
        )
      data_gal['z_err'] = per_gal_err
      logger.info(
        f"precompute_p_cat: using the catalog's own per-galaxy z_err for "
        f"all {len(has_real_err):,} galaxies (z_err={z_err!r}: no flat "
        "fallback configured)."
      )
    else:
      data_gal['z_err'] = np.where(has_real_err, per_gal_err, fallback_z_err)
      logger.info(
        f"precompute_p_cat: using the catalog's own per-galaxy z_err for "
        f"{int(np.sum(has_real_err)):,}/{len(has_real_err):,} galaxies; "
        f"falling back to z_err={z_err}*(1+z) for the remaining "
        f"{n_missing:,}."
      )
  else:
    if fallback_z_err is None:
      raise ValueError(
        f"[catalog] z_err={z_err!r} requires the catalog to provide a "
        f"per-galaxy 'z_err' column, but none was found in "
        f"{fname_data_gal!r} (see load_galaxy_catalog)."
      )
    data_gal['z_err'] = fallback_z_err

  nevents     = len(data_gw_pixelated.dL)
  max_npixels = data_gw_pixelated.pixels_opt_nsides.shape[1]

  if mask_gal is not None:
    logger.info("Applying mask to galaxy catalog")
    mask_gal = np.asarray(mask_gal)
    data_gal = {k: v[mask_gal] for k, v in data_gal.items()}

  if reshuffle:
    logger.info("Perturbing galaxy redshifts with each galaxy's own resolved z_err")
    data_gal['z'] = np.random.normal(data_gal['z'], data_gal['z_err'])

  # Precompute pixel indices for every nside present in the GW data
  for ns in np.unique(data_gw_pixelated.opt_nsides):
    pixn = f"pix{ns}"
    if pixn not in data_gal:
      logger.info(f"Computing catalog pixel indexes for nside={ns}")
      data_gal[pixn] = angles.find_pix_RAdec(data_gal['ra'], data_gal['dec'], ns)
    else:
      logger.info(f"Catalog pixel indexes for nside={ns} already present")

  # ---- per-event p_cat computation -------------------------------------------
  p_bkg_fn = completeness.p_bkg  # used only when sumgauss == "pbkg"

  def _select(nside_event, event_pix_indexes, z_min, z_max):
    pixn = f"pix{nside_event}"
    good_pix = event_pix_indexes[event_pix_indexes != -100]
    mask_pix = jnp.isin(data_gal[pixn], good_pix)
    sel = {k: v[mask_pix] for k, v in data_gal.items()}
    mask_z = (sel['z'] > z_min) & (sel['z'] < z_max)
    return {k: v[mask_z] for k, v in sel.items()}

  def _compute_event(nside_event, event_pix_indexes, z_grid):
    pixn = f"pix{nside_event}"
    gal  = _select(nside_event, event_pix_indexes, z_grid[0], z_grid[-1])
    gal_pix  = gal[pixn]
    good_pix = event_pix_indexes[event_pix_indexes != -100]

    if sumgauss == "dVdz":
      p_cat = np.array([_sum_gaussians_ucv(z_grid,
          gal["z"][gal_pix == p], gal["z_err"][gal_pix == p],
          cosmo, weights=gal["w"][gal_pix == p]) for p in good_pix])
    elif sumgauss == "pbkg":
      p_cat = np.array([_sum_gaussians_pbkg(z_grid,
          gal["z"][gal_pix == p], gal["z_err"][gal_pix == p],
          cosmo, p_bkg_fn, weights=gal["w"][gal_pix == p]) for p in good_pix])
    else:
      raise ValueError(f"Unknown sumgauss option '{sumgauss}'. Choose 'dVdz' or 'pbkg'.")

    p_cat[~np.isfinite(p_cat)] = 0.

    if len(good_pix) < max_npixels:
      padding = np.full((max_npixels - len(good_pix), len(z_grid)), -100.)
      p_cat = np.concatenate([p_cat, padding], axis=0)

    N_gal = int(np.sum([len(gal["z"][gal_pix == p]) for p in good_pix]))
    return p_cat, N_gal

  logger.info(f"Computing p_cat (exact local-quadrature per-galaxy kernel normalization) ...")
  zgrids_np = np.asarray(z_grids)
  nsides_np = np.asarray(data_gw_pixelated.opt_nsides)
  pixels_np = np.asarray(data_gw_pixelated.pixels_opt_nsides)

  results = [_compute_event(nsides_np[e], pixels_np[e], zgrids_np[e]) for e in range(nevents)]
  p_cat_list, N_gal_list = zip(*results)

  p_cat   = jnp.asarray(p_cat_list)                                   # (Nev, Npix, Nz)
  N_gal   = jnp.asarray(N_gal_list)                                   # (Nev,)
  P_compl = catalog_P_compl(completeness, z_grids)                    # (Nev, 1, Nz) or (Nev, Npix, Nz)

  return p_cat, N_gal, P_compl


def save_p_cat(fname: str,
               p_cat:   jnp.ndarray,
               N_gal:   jnp.ndarray,
               P_compl: jnp.ndarray,
               z_grids: jnp.ndarray,
               ) -> None:
  """Save precomputed catalog arrays to an HDF5 file.

  Args:
    fname (str): Output file path.
    p_cat (jnp.ndarray): Shape ``(Nev, Npix, Nz)``.
    N_gal (jnp.ndarray): Shape ``(Nev,)``.
    P_compl (jnp.ndarray): Shape ``(Nev, 1, Nz)``.
  """
  logger.info(f"Saving p_cat to '{fname}'")
  with h5py.File(fname, 'w') as f:
    f.create_dataset('p_cat',   data=np.asarray(p_cat))
    f.create_dataset('N_gal',   data=np.asarray(N_gal))
    f.create_dataset('P_compl', data=np.asarray(P_compl))
    f.create_dataset('z_grids', data=np.asarray(z_grids))
    f.attrs['p_cat_shape']   = p_cat.shape
    f.attrs['N_gal_shape']   = N_gal.shape
    f.attrs['P_compl_shape'] = P_compl.shape


def load_p_cat(fname: str) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
  """Load precomputed catalog arrays from an HDF5 file.

  Args:
    fname (str): Path to a file previously written by :func:`save_p_cat`.

  Returns:
    Tuple ``(p_cat, N_gal, P_compl)`` as JAX arrays.
  """
  logger.info(f"Loading p_cat from '{fname}'")
  with h5py.File(fname, 'r') as f:
    p_cat   = jnp.array(f['p_cat'][:])
    N_gal   = jnp.array(f['N_gal'][:])
    P_compl = jnp.array(f['P_compl'][:])
    z_grids = jnp.array(f['z_grids'][:])
  return p_cat, N_gal, P_compl, z_grids


####################
# Useful functions #
####################

def _gaussian(x, mu, sigma):
  return np.power(2 * np.pi * sigma**2, -0.5) * np.exp(-0.5 * ((x - mu) / sigma)**2)


_NORM_NSIGMA = 5.0    # local quadrature half-width, in units of each galaxy's sigma
_NORM_NQUAD  = 64     # quadrature nodes per galaxy (trapezoid on a Gaussian: spectrally accurate)
_NORM_NREF   = 4096   # log-spaced reference grid for f(z) = dVc/dz or p_bkg


def _local_quadrature_norm(mu, sigma, z_ref, f_ref, n_sigma=_NORM_NSIGMA, n_quad=_NORM_NQUAD):
  r"""Exact per-galaxy normalization :math:`\int N(z;\mu_j,\sigma_j)\, f(z)\, dz`.

  Evaluated for all galaxies at once (vectorized, no Python loop over galaxies) by
  trapezoid quadrature on ``n_quad`` nodes spanning ``[max(mu - n_sigma*sigma, 0),
  mu + n_sigma*sigma]``, with ``f`` interpolated (linear in log z) from the dense,
  log-spaced reference table ``(z_ref, f_ref)``. Because the nodes are placed relative
  to each galaxy's own ``mu, sigma``, this resolves arbitrarily narrow kernels and can
  never underflow to 0 (the failure of the old ``trapz`` over the shared z-grid), and it
  does not assume ``f`` is smooth across the kernel (the failure of the former ``f(mu)``
  shortcut for wide ``z_err`` at low z). Returns ``inf`` where the integral is not
  positive (e.g. kernel entirely outside the support of ``f``), so that such a galaxy
  contributes 0 instead of NaN.
  """
  lo = np.maximum(mu - n_sigma * sigma, 0.)
  hi = mu + n_sigma * sigma
  t = np.linspace(0., 1., n_quad)
  zq = lo[:, None] + (hi - lo)[:, None] * t[None, :]                       # (Ngal, Nq)
  fq = np.interp(np.log(np.maximum(zq, z_ref[0])), np.log(z_ref), f_ref)   # (Ngal, Nq)
  integrand = _gaussian(zq, mu[:, None], sigma[:, None]) * fq
  norm = np.sum(0.5 * (integrand[:, 1:] + integrand[:, :-1]) * np.diff(zq, axis=1), axis=1)
  return np.where(norm > 0., norm, np.inf)


def _reference_table(z_grid, mu, sigma, f_callable, cosmo_params, n_sigma=_NORM_NSIGMA):
  """Dense log-spaced table of ``f(z)`` covering every galaxy's quadrature window."""
  z_hi = max(float(z_grid[-1]), float(np.max(mu + n_sigma * sigma)))
  z_ref = np.geomspace(1e-6, z_hi, _NORM_NREF)
  f_ref = np.asarray(f_callable(cosmo_params, jnp.asarray(z_ref)), dtype=np.float64)
  return z_ref, f_ref


def _sum_gaussians(z_grid, mu, sigma, cosmo_params, f_callable, weights=None):
  """Weight-averaged sum of per-galaxy kernels ``N(z; mu_j, sigma_j) f(z) / norm_j`` on ``z_grid``.

  Each kernel is divided by its exact integral ``int N f dz`` (local quadrature), so it integrates to 1 over z.
  The sum is divided by sum(weights), so the result integrates to ~1 per sky pixel.
  """
  if len(mu) == 0:
    return np.zeros_like(z_grid)
  if weights is None:
    weights = np.ones(len(mu))
  mu, sigma, weights = (np.asarray(x, dtype=np.float64) for x in (mu, sigma, weights))
  z_grid = np.asarray(z_grid, dtype=np.float64)
  f_grid = np.asarray(f_callable(cosmo_params, jnp.asarray(z_grid)), dtype=np.float64)
  gauss = _gaussian(z_grid[:, np.newaxis], mu, sigma) * f_grid[:, np.newaxis]
  z_ref, f_ref = _reference_table(z_grid, mu, sigma, f_callable, cosmo_params)
  nrm = _local_quadrature_norm(mu, sigma, z_ref, f_ref)
  return np.sum(weights * gauss / nrm, axis=1) / np.sum(weights)


def _sum_gaussians_ucv(z_grid, mu, sigma, cosmo_params, weights=None):
  """Galaxy kernels weighted by the comoving volume element dVc/dz (uniform comoving density)."""
  return _sum_gaussians(z_grid, mu, sigma, cosmo_params, dVcdz_at_z, weights)


def _sum_gaussians_pbkg(z_grid, mu, sigma, cosmo_params, p_bkg, weights=None):
  """Galaxy kernels weighted by the completeness object's background p_bkg(z)."""
  return _sum_gaussians(z_grid, mu, sigma, cosmo_params, p_bkg, weights)



##########################################################
# SKY-AVERAGED SELECTION DENSITY (icarogw `average=True`) #
##########################################################

def allsky_selection_curve(completeness, cosmo_fid, fname_data_gal, weights=None, mask_gal=None, z_err=0.001,
                           nside_sky=32, z_range=(1e-4, 10.0)):
  r"""All-sky average of the catalog + background redshift density, used for the selection term (N_exp).

  icarogw computes the expected number of detections with a *sky-averaged* galaxy density (area-weighted over the whole
  sky), not with the homogeneous ``p_bkg``. This returns, on a fixed z grid and at the fiducial cosmology,

    s(z) = < fR_pix * p_cat_pix(z) + (1 - P_pix(z)) * p_bkg(z) >_pix ,   (equal-area healpix pixels, ``nside_sky``)

  with ``p_cat_pix`` the weighted sum of unit-normalised galaxy kernels in the pixel (same kernels as ``precompute_p_cat``),
  ``P_pix(z)`` the mth completeness averaged over the nside-``completeness.nside`` sub-pixels, ``fR_pix = int P_pix p_bkg dz``
  and ``p_bkg = dVc/dz`` (raw, as ``mth_completeness.p_bkg``). Pixels without a valid m_thr (<= 0) have P = 0 (pure background).
  Only valid for ``mth_completeness`` (needs ``mth_map``, ``_mu_at_z``, ``_frac_observed``). The H0 dependence of s is exactly
  (H0_fid/H0)^3 (dVc/dz scales as H0^-3 at fixed Om), applied by :class:`selection_averaged_catalog`.

  Returns ``(z, s, p_bkg)`` as numpy arrays (all at the fiducial cosmology).
  """
  import healpy as hp
  for attr in ("mth_map", "_mu_at_z", "_frac_observed"):
    if not hasattr(completeness, attr):
      raise TypeError("allsky_selection_curve requires an mth_completeness object")
  data_gal = load_galaxy_catalog(fname_data_gal, backend='numpy')
  ra, dec, zg, ze = (np.asarray(data_gal[k], dtype=float) for k in ("ra", "dec", "z", "z_err"))
  w = np.ones_like(zg) if weights is None else np.asarray(weights, dtype=float)
  if mask_gal is not None:
    m = np.asarray(mask_gal)
    ra, dec, zg, ze, w = ra[m], dec[m], zg[m], ze[m], w[m]
  # per-galaxy z error: catalog value where finite and > 0, else flat z_err*(1+z) (same rule as precompute_p_cat)
  bad = ~(np.isfinite(ze) & (ze > 0))
  if bad.any():
    if isinstance(z_err, str):
      raise ValueError(f"{int(bad.sum())} galaxies lack a per-galaxy z_err and z_err={z_err!r} gives no fallback")
    ze = np.where(bad, float(z_err) * (1. + zg), ze)

  z0, z1 = float(z_range[0]), float(z_range[1])
  parts = [np.geomspace(z0, 0.02, 100, endpoint=False), np.linspace(0.02, min(1.0, z1), 980, endpoint=False)]
  if z1 > 1.0:
    parts.append(np.linspace(1.0, z1, 120))
  zc = np.concatenate(parts)

  npx = hp.nside2npix(nside_sky)
  pg = hp.ang2pix(nside_sky, np.pi / 2. - dec, ra, nest=False)
  order = np.argsort(pg); bnd = np.searchsorted(pg[order], np.arange(npx + 1))
  logger.info(f"allsky_selection_curve: {len(zg):,} galaxies, nside_sky={nside_sky} ({npx} pixels), {len(zc)} z points")

  # p_cat per sky pixel (unit-normalised kernels, divided by the sum of weights -> integrates to ~1 per non-empty pixel)
  cat_sum = np.zeros(len(zc))
  # pixel completeness P_pix(z) and fR_pix; background accumulated on the fly (chunked: memory)
  cosmo_np = cosmo_fid
  pb = np.asarray(completeness.p_bkg(cosmo_fid, jnp.asarray(zc)), dtype=float)
  mu = np.asarray(completeness._mu_at_z(jnp.asarray(zc)))
  mth = np.asarray(completeness.mth_map, dtype=float)
  nside_m, nest_m = completeness.nside, completeness.nest
  th, ph = hp.pix2ang(nside_m, np.arange(hp.nside2npix(nside_m)), nest=nest_m)
  p_sky_of_m = hp.ang2pix(nside_sky, th, ph, nest=False)
  Ppix = np.zeros((npx, len(zc))); cnt = np.zeros(npx)
  for c0 in range(0, len(mth), 4096):
    sl = slice(c0, c0 + 4096); m_ = mth[sl]; g_ = m_ > 0
    if not g_.any():
      np.add.at(cnt, p_sky_of_m[sl], 1); continue
    F = np.zeros((len(m_), len(zc)))
    F[g_] = np.asarray(completeness._frac_observed(jnp.asarray(m_[g_][:, None] - mu[None, :])))
    np.add.at(Ppix, p_sky_of_m[sl], F); np.add.at(cnt, p_sky_of_m[sl], 1)
  Ppix /= np.maximum(cnt, 1)[:, None]
  fR = np.trapezoid(Ppix * pb[None, :], zc, axis=1)

  for p in range(npx):
    ii = order[bnd[p]:bnd[p + 1]]
    ii = ii[(zg[ii] > zc[0]) & (zg[ii] < zc[-1])]
    if len(ii):
      pc = _sum_gaussians_ucv(zc, zg[ii], ze[ii], cosmo_np, weights=w[ii])
      cat_sum += fR[p] * np.nan_to_num(pc)
  s = (cat_sum + np.sum(1. - Ppix, axis=0) * pb) / npx
  return zc, s, pb


class selection_averaged_catalog(pixelated_catalog):
  """``pixelated_catalog`` whose ``p_bkg`` (the redshift density used by the selection / N_exp, via ``pop_rate_det``) is the
  all-sky-averaged catalog + background density ``s(z)`` of :func:`allsky_selection_curve`, scaled by (H0_fid/H0)^3.
  The likelihood term ``p_gal`` is unchanged (it keeps the completeness object's own ``p_bkg``)."""

  def __init__(self, base: pixelated_catalog, z_curve, s_curve, H0_fid: float):
    self.__dict__.update(base.__dict__)
    self._z_curve = jnp.asarray(z_curve); self._s_curve = jnp.asarray(s_curve); self._H0_fid = float(H0_fid)
    # instance attribute: shadows the p_bkg bound in pixelated_catalog.__init__ (p_gal below does not use it)
    self.p_bkg = self._p_bkg_selection

  def _p_bkg_selection(self, cosmo_lambdas, z, distances=None):
    return jnp.interp(z, self._z_curve, self._s_curve, left=0., right=0.) * (self._H0_fid / cosmo_lambdas.H0) ** 3

  def p_gal(self, cosmo_lambdas, z, dL=None):
    fR    = jnp.atleast_3d(self.fR(cosmo_lambdas))
    p_bkg = self.completeness.p_bkg(cosmo_lambdas, z, dL)[:, jnp.newaxis, :]
    p_gal = fR * self.p_cat + (1. - self.P_compl) * p_bkg
    return jnp.where(self.p_cat != -100., p_gal, -100.)
