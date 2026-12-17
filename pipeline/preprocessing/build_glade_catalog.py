#!/usr/bin/env python3
"""
Reduce the full public GLADE+ catalog (glade.elte.hu, ~22.5M rows / ~6GB .txt)
to a compact Ks-band-selected galaxy catalog in the HDF5 schema expected by
`CHIMERA.data.load_galaxy_catalog` (keys `ra_gal`, `dec_gal`, `z_cgal`, plus
`z_err` -- GLADE+'s own per-galaxy redshift uncertainty, used by
`CHIMERA.catalog.catalog.precompute_p_cat` in place of its flat
`[catalog].z_err * (1+z)` TOML fallback wherever GLADE+ gives a real value),
for use with the new `mth_completeness` class
(CHIMERA/catalog/completeness.py) and the GLADE+ Ks-band m_thr map from
https://zenodo.org/records/20378418 (see arXiv:2605.27227, App. B).

GLADE+.txt is NOT downloaded by this script -- fetch it yourself first, e.g.:

    wget -c http://elysium.elte.hu/~dalyag/GLADE+.txt -O GLADE+.txt

(this could not be done automatically from the Claude session that produced
this script: the browser hangs trying to render the un-attachment-headered
6GB file inline, and the sandbox's outbound network cannot resolve
elysium.elte.hu -- a direct manual download is the simplest fix).

Column schema (verified against https://glade.elte.hu/, GLADE+.txt, 40
whitespace-separated columns, missing values given as the literal string
"null"):

    1  GLADE no          9  RA [deg]         19 K     [mag]   28 z_helio
    2  PGC no            10 Dec [deg]        20 K_err [mag]   29 z_cmb
    3  GWGC name         11 B     [mag]      21 W1    [mag]   30 z flag
    4  HyperLEDA name    12 B_err [mag]      22 W1_err[mag]   31 v_err
    5  2MASS name        13 B flag           23 W2    [mag]   32 z_err
    6  WISExSCOS name    14 B_Abs [mag]      24 W2_err[mag]   33 d_L    [Mpc]
    7  SDSS-DR16Q name   15 J     [mag]      25 W1 flag       34 d_L_err[Mpc]
    8  Object type flag  16 J_err [mag]      26 B_J   [mag]   35 dist flag
                          17 H     [mag]      27 B_J_err      36 M*
                          18 H_err [mag]                      37 M*_err
                                                                38 M* flag
                                                                39 log10(merger rate)
                                                                40 merger rate err

Default selection cuts (Ks-band catalog, matching the convention described in
arXiv:2605.27227 Sec. II/App. B -- "all galaxies in GLADE+ with measurements in
the near-infrared Ks band", same selection as used for GWTC-3.0/GWTC-4.0):
  - Object type flag (col 8) != 'Q'   (drop SDSS quasar-only entries)
  - K magnitude (col 19) is present (not "null")
  - dist flag (col 35) in {1, 2, 3}   (a redshift/distance is actually available)
  - z_cmb (col 29) > 0                (drop non-physical/placeholder redshifts)
  - duplicate-entry removal (see below) -- ON by default
  - NO explicit Galactic Zone-of-Avoidance cut by default (see below for why)

Galactic Zone-of-Avoidance (ZoA): turns out you don't need one
-------------------------------------------------------------------------
Earlier versions of this script added an explicit Galactic-latitude mask here
(the paper states, Sec. 3.2: "covers almost the entire sky except for the
Milky Way area, where dust and stars obscure background galaxies", and
Table 1 gives 37,201 deg^2 vs 41,253 deg^2 full-sky). Two things were tried:
  1. A parametric 2MASS/2MPZ-convention cut (|b|<5 deg everywhere, |b|<10 deg
     near the bulge |l|<30 deg) -- only ~96% pixel-agreement with the paper's
     own footprint (arXiv:2605.27227 doesn't give the exact numeric cut in
     its own text; it defers to Abac et al. 2023a/2025b, unavailable here).
  2. Looking up each galaxy's pixel directly in the shipped ground-truth map
     `mth_map_GLADEplus_bandK_nside128_pixel_indexNone_mingals1.fits`
     (https://zenodo.org/records/20378418) -- ~99.99% pixel-exact, but
     requires that extra downloaded file.

Checking (2) against the catalog with NO Galactic mask applied at all
revealed why: of the paper's 177,295-pixel footprint, 177,284 (99.994%) are
ALREADY populated by this script's basic Ks-band selection alone, with no
Galactic-coordinate cut of any kind. In other words, the "Zone of Avoidance"
in the paper's footprint isn't an extra cut layered on top of the catalog --
it just IS wherever GLADE+ has at least one Ks-band galaxy (consistent with
the "mingals1" in the ground-truth map's filename: pixels below that minimum
count are the ones stored as mth=0, i.e. excluded). Real extinction and
stellar crowding near the Galactic plane already suppress GLADE+'s own
detections there, so the basic quality cuts automatically reproduce the same
footprint -- no extra geometric exclusion, and no external file, needed.

So the current default is: apply NO Galactic cut at all, just the basic
quality cuts + dedup. This is simpler, doesn't need the Zenodo file, and is
MORE accurate than the old parametric default (99.99% vs 96.2% pixel
agreement -- see the validation section below for the full comparison). The
old behaviors are both still available as opt-ins if you want them:
  --zoa-parametric        use the old |b|/|l| cut (--zoa-b-min etc. tune it)
  --zoa-mask-fits <path>  look up the shipped ground-truth map directly
(mutually exclusive; using neither, the new default, is recommended).

Residual duplicate entries in GLADE+ itself (added 2026-10-19, after the
--zoa-mask-fits footprint fix closed the sky-coverage gap but left N_gal
still ~1.4% above Table 1)
-------------------------------------------------------------------------
With --zoa-mask-fits giving an essentially exact footprint match (37,198 vs
37,201 deg^2), N_gal was still 1,004,391 vs Table 1's 9.9e5 -- and only 64
galaxies differ from the fully unmasked count, so the remaining gap is NOT
a sky-position/ZoA effect at all. A nearest-neighbor check (scipy cKDTree on
the full catalog) found that 2.3% of entries have another entry within 3
arcsec, and of THOSE, essentially 100% agree in K magnitude to better than
0.01 mag (not just "similar" -- for a chance projection of two unrelated
galaxies you'd expect K to differ by order-1 mag) and the large majority
agree in z_cmb to dz/(1+z) < 0.01. Eyeballing a sample of these pairs (see
the module's git history / session log) shows e.g. ra differing only in
rounding (186.454000 vs 186.453842) with IDENTICAL K to 3 decimals -- this
is not two physically close galaxies, it's the same GLADE+ object entered
twice (GLADE+ merges 6 sub-catalogs -- GWGC, HyperLEDA, 2MASS XSC, 2MPZ,
WISExSCOS, SDSS-DR16Q -- and its own cross-match/merge is documented to
leave some residual unmerged duplicates).

Deduplicating (keep one representative per connected cluster of entries
within --dedup-radius-arcsec on sky AND consistent in z and K) brings the
catalog down to ~992,000-994,000 galaxies, depending on the exact radius
(3-30 arcsec all give a similar answer -- true duplicates are overwhelmingly
sub-arcsecond, so the result is not sensitive to this choice past ~3 arcsec).
Table 1 only quotes N_gal to 2 significant figures ("9.9e5" covers the whole
range 985,000-994,999), so this result is a genuine match, not just "closer"
-- there's no basis for tuning further to hit a more precise target that the
paper itself doesn't give.

Pixel-by-pixel validation against the paper's own footprint (added after
comparing this mask against the shipped ground-truth map)
-------------------------------------------------------------------------
The Zenodo data release (arXiv:2605.27227) ships the exact HEALPix map the
paper used, `mth_map_GLADEplus_bandK_nside128_pixel_indexNone_mingals1.fits`
(nside=128, RING order). In that map, and in the paper's own plotting code
(`data_completeness_plot_O4b.py`), a pixel is "in the catalog footprint" iff
`mth_map[pix] != 0` (NOT `np.isfinite` -- every pixel in the file is finite,
including fully-masked ones, which are stored as exact 0.0). Using that
criterion, `(mth_map != 0).sum() * pixel_area` = 37200.6 deg^2, matching
Table 1's 37201 deg^2 almost exactly -- confirming this really is the ground
truth for "sky coverage."

Comparing that ground-truth footprint pixel-by-pixel against this script's
parametric |b|/|l| mask (at nside=128): 170,555 of 177,295 paper-footprint
pixels agree (96.2%), with only 6,740 pixels (~1414 deg^2) that the paper
includes and this mask wrongly excludes, and 46 pixels (~10 deg^2) the other
way around. The mismatch is NOT a uniform-|b| problem -- no single
`--zoa-b-min` value does better than ~92% agreement (checked b_min = 3..10
deg) -- because the real Zone of Avoidance is asymmetric in Galactic
longitude (much wider toward the bulge, l~0, than toward the anticenter,
l~180, following dust/stellar-density contours, not a fixed-width latitude
strip): of the 6,740 missed pixels, the majority (5,746) sit at |l| > 90 deg
and |b| < 10 deg, i.e. in the anticenter direction where the paper's real
(presumably extinction-map-based) cut is much narrower than our fixed
|b|<5 deg band.

Given that, and the finding above that the basic Ks-band cuts alone already
reproduce 99.994% of this footprint with no cut at all, the RECOMMENDED
(and default) mode is now neither of these -- --zoa-parametric and
--zoa-mask-fits are both kept only as opt-in alternatives/cross-checks, not
because either is needed to match Table 1.
"""
import argparse
import sys
import numpy as np
import pandas as pd
import h5py
import healpy as hp
from astropy.coordinates import SkyCoord
import astropy.units as u
from scipy.spatial import cKDTree
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

GLADE_COLUMNS = [
    "glade_no", "pgc_no", "gwgc_name", "hyperleda_name", "2mass_name",
    "wisexscos_name", "sdssdr16q_name", "obj_type_flag", "ra", "dec",
    "B", "B_err", "B_flag", "B_Abs", "J", "J_err", "H", "H_err",
    "K", "K_err", "W1", "W1_err", "W2", "W2_err", "W1_flag",
    "BJ", "BJ_err", "z_helio", "z_cmb", "z_flag", "v_err", "z_err",
    "dL", "dL_err", "dist_flag", "Mstar", "Mstar_err", "Mstar_flag",
    "log_merger_rate", "log_merger_rate_err",
]
assert len(GLADE_COLUMNS) == 40

NAME_COLS = ["gwgc_name", "hyperleda_name", "2mass_name", "wisexscos_name", "sdssdr16q_name"]
NUMERIC_COLS = [c for c in GLADE_COLUMNS if c not in NAME_COLS + ["obj_type_flag"]]


def zoa_keep_mask(ra_deg, dec_deg, b_min=5.0, bulge_b_min=10.0, bulge_l_max=30.0):
    """Standard 2MASS/2MPZ Zone-of-Avoidance mask (Bilicki et al. 2014 convention).
    Returns a boolean array, True = keep (i.e. OUTSIDE the avoidance zone).
    See the module docstring's ZoA section for why this is an approximation,
    not a verified-exact replica of arXiv:2605.27227's own cut (~96% pixel
    agreement with the paper's own footprint -- use --zoa-mask-fits for exact).
    """
    if len(ra_deg) == 0:
        return np.zeros(0, dtype=bool)
    gal = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs").galactic
    b = gal.b.deg
    l_centered = ((gal.l.deg + 180.0) % 360.0) - 180.0  # wrap to (-180, 180] so |l| near 0 is simple
    exclude = (np.abs(b) < b_min) | ((np.abs(b) < bulge_b_min) & (np.abs(l_centered) < bulge_l_max))
    return ~exclude


def load_fits_footprint_mask(fits_path):
    """Load a HEALPix m_thr FITS map (e.g. the shipped
    mth_map_GLADEplus_bandK_nside128_...fits ground truth) and return
    (nside, boolean-footprint-array) where footprint[pix] is True iff that
    pixel is inside the catalog's real footprint. Matches the convention used
    in the paper's own plotting code (data_completeness_plot_O4b.py):
    in-footprint <=> mth_map[pix] != 0 (every pixel in these files is finite,
    including masked/empty ones, which are stored as exact 0.0 -- so
    np.isfinite() alone would wrongly return the full sky).
    """
    mthr_map = hp.read_map(fits_path)  # shipped maps are RING-ordered
    nside = hp.get_nside(mthr_map)
    return nside, (mthr_map != 0)


def zoa_keep_mask_fits(ra_deg, dec_deg, nside, footprint):
    """Exact ZoA mask: look up each galaxy's own HEALPix pixel (at the FITS
    map's nside, RING order) in the paper's own footprint map. True = keep.
    """
    if len(ra_deg) == 0:
        return np.zeros(0, dtype=bool)
    theta = np.radians(90.0 - dec_deg)
    phi = np.radians(ra_deg)
    pix = hp.ang2pix(nside, theta, phi, nest=False)
    return footprint[pix]


def dedup_catalog(ra_deg, dec_deg, z, K, K_err=None, radius_arcsec=3.0,
                   dz_rel_max=0.01, dK_max=0.3, n_neighbors=6):
    """Remove residual duplicate GLADE+ entries (see the module docstring's
    duplicate-entries section). Two entries are considered the same physical
    galaxy, duplicated across GLADE+'s merged sub-catalogs, if they are within
    `radius_arcsec` on sky AND agree in redshift (dz/(1+z) < dz_rel_max) AND
    agree in K magnitude (|dK| < dK_max). Clusters of 3+ mutually-close
    duplicates are merged via connected components (not just nearest-neighbor
    pairs), so chains are handled correctly.

    Returns a boolean keep-mask (True = keep), selecting one representative
    per cluster -- the one with the smallest K_err if given, else the lowest
    index.
    """
    n = len(ra_deg)
    if n == 0:
        return np.zeros(0, dtype=bool)

    x = np.cos(np.radians(dec_deg)) * np.cos(np.radians(ra_deg))
    y = np.cos(np.radians(dec_deg)) * np.sin(np.radians(ra_deg))
    zc = np.sin(np.radians(dec_deg))
    xyz = np.column_stack([x, y, zc])

    tree = cKDTree(xyz)
    k = min(n_neighbors, n)
    dist, idx = tree.query(xyz, k=k, workers=-1)
    if k == 1:
        # Degenerate case: fewer galaxies than n_neighbors -- nothing to dedup against.
        return np.ones(n, dtype=bool)

    rows_list, cols_list = [], []
    for col in range(1, k):
        chord = dist[:, col]
        sep_arcsec = np.degrees(2 * np.arcsin(np.clip(chord / 2, 0, 1))) * 3600
        j = idx[:, col]
        dz_rel = np.abs(z - z[j]) / (1 + z)
        dK = np.abs(K - K[j])
        edge = (sep_arcsec < radius_arcsec) & (dz_rel < dz_rel_max) & (dK < dK_max)
        i_idx = np.where(edge)[0]
        rows_list.append(i_idx)
        cols_list.append(j[edge])

    rows = np.concatenate(rows_list + cols_list)
    cols = np.concatenate(cols_list + rows_list)
    data = np.ones(len(rows), dtype=bool)
    graph = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    n_components, labels = connected_components(graph, directed=False)

    keep = np.zeros(n, dtype=bool)
    # Pick one representative per cluster: smallest K_err if available, else lowest index.
    if K_err is not None:
        order = np.lexsort((np.arange(n), np.nan_to_num(K_err, nan=np.inf)))
    else:
        order = np.arange(n)
    seen = np.zeros(n_components, dtype=bool)
    for i in order:
        lab = labels[i]
        if not seen[lab]:
            seen[lab] = True
            keep[i] = True
    return keep


def filter_chunk(chunk, require_K=True, exclude_quasars=True, dist_flags=(1, 2, 3),
                  apply_zoa=True, zoa_b_min=5.0, zoa_bulge_b_min=10.0, zoa_bulge_l_max=30.0,
                  zoa_fits_nside=None, zoa_fits_footprint=None):
    """Apply the Ks-band galaxy-catalog quality cuts (plus the ZoA mask) to one chunk.
    If zoa_fits_footprint is given, it is used instead of the parametric
    |b|/|l| cut (see load_fits_footprint_mask / --zoa-mask-fits).
    """
    mask = np.ones(len(chunk), dtype=bool)

    if exclude_quasars:
        mask &= (chunk["obj_type_flag"] != "Q")
    if require_K:
        mask &= np.isfinite(chunk["K"].to_numpy())
    mask &= chunk["dist_flag"].isin(dist_flags).to_numpy()
    mask &= (chunk["z_cmb"].to_numpy() > 0)

    sel = chunk.loc[mask]

    if apply_zoa and len(sel) > 0:
        # Coordinate transform is the expensive part -- only run it on the
        # already quality-cut subset, not the full raw chunk.
        if zoa_fits_footprint is not None:
            keep_zoa = zoa_keep_mask_fits(sel["ra"].to_numpy(), sel["dec"].to_numpy(),
                                           zoa_fits_nside, zoa_fits_footprint)
        else:
            keep_zoa = zoa_keep_mask(sel["ra"].to_numpy(), sel["dec"].to_numpy(),
                                      b_min=zoa_b_min, bulge_b_min=zoa_bulge_b_min,
                                      bulge_l_max=zoa_bulge_l_max)
        sel = sel.loc[keep_zoa]

    return sel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("glade_txt", help="Path to the raw GLADE+.txt file")
    p.add_argument("-o", "--output", default="glade_plus_ks_catalog.h5",
                   help="Output HDF5 path (default: %(default)s)")
    p.add_argument("--chunksize", type=int, default=500_000,
                   help="Rows per chunk while streaming the 6GB file (default: %(default)s)")
    p.add_argument("--z-max", type=float, default=None,
                   help="Optional upper redshift (z_cmb) cut, applied in addition to the default cuts")
    p.add_argument("--keep-quasars", action="store_true",
                   help="Do not exclude Object-type-flag=='Q' (SDSS quasar) entries")
    p.add_argument("--allow-missing-K", action="store_true",
                   help="Do not require a measured K-band magnitude (keeps non-Ks-selected rows)")
    p.add_argument("--zoa-parametric", action="store_true",
                   help="Opt in to the old parametric Galactic-latitude Zone-of-Avoidance cut "
                        "(--zoa-b-min etc.). NOT needed by default: the basic Ks-band quality "
                        "cuts alone already reproduce ~99.99%% of the paper's footprint with no "
                        "Galactic-coordinate cut at all (see the module docstring). This flag is "
                        "kept only for comparison/legacy use; it's LESS accurate than the default "
                        "(~96%% vs ~99.99%% pixel agreement with Table 1's footprint). Mutually "
                        "exclusive with --zoa-mask-fits.")
    p.add_argument("--zoa-b-min", type=float, default=5.0,
                   help="With --zoa-parametric: exclude |Galactic latitude b| below this value "
                        "everywhere, degrees (default: %(default)s)")
    p.add_argument("--zoa-bulge-b-min", type=float, default=10.0,
                   help="With --zoa-parametric: wider |b| exclusion near the Galactic bulge, "
                        "degrees (default: %(default)s)")
    p.add_argument("--zoa-bulge-l-max", type=float, default=30.0,
                   help="With --zoa-parametric: Galactic longitude range |l| < this value "
                        "(centered on l=0) over which --zoa-bulge-b-min applies, degrees "
                        "(default: %(default)s)")
    p.add_argument("--zoa-mask-fits", type=str, default=None,
                   help="Opt in to looking up each galaxy's pixel directly in a HEALPix m_thr "
                        "FITS map (e.g. the shipped "
                        "mth_map_GLADEplus_bandK_nside128_pixel_indexNone_mingals1.fits from "
                        "https://zenodo.org/records/20378418), keeping it iff mth_map[pix] != 0. "
                        "NOT needed by default -- see --zoa-parametric's help and the module "
                        "docstring for why. Useful mainly as a direct cross-check against the "
                        "paper's own derived footprint. Mutually exclusive with --zoa-parametric.")
    p.add_argument("--no-dedup", action="store_true",
                   help="Disable duplicate-entry removal (default: applied). Without it, "
                        "expect ~1-1.4%% more galaxies than Table 1 due to residual duplicate "
                        "entries in GLADE+'s own merge of its 6 sub-catalogs -- see the module "
                        "docstring's duplicate-entries section.")
    p.add_argument("--dedup-radius-arcsec", type=float, default=3.0,
                   help="Sky-match radius for duplicate detection, arcsec (default: %(default)s). "
                        "Result is not very sensitive to this above ~3 arcsec -- real duplicates "
                        "are overwhelmingly sub-arcsecond.")
    p.add_argument("--dedup-dz-rel", type=float, default=0.01,
                   help="Max dz/(1+z) between two entries to treat them as the same galaxy "
                        "(default: %(default)s)")
    p.add_argument("--dedup-dk-mag", type=float, default=0.3,
                   help="Max |K1-K2| (mag) between two entries to treat them as the same galaxy "
                        "(default: %(default)s)")
    args = p.parse_args()

    if args.zoa_parametric and args.zoa_mask_fits is not None:
        p.error("--zoa-parametric and --zoa-mask-fits are mutually exclusive "
                "(and neither is needed by default -- see the module docstring).")

    apply_zoa = args.zoa_parametric or (args.zoa_mask_fits is not None)
    zoa_fits_nside = zoa_fits_footprint = None
    if args.zoa_mask_fits is not None:
        zoa_fits_nside, zoa_fits_footprint = load_fits_footprint_mask(args.zoa_mask_fits)
        print(f"Using exact FITS-footprint ZoA mask from {args.zoa_mask_fits} "
              f"(nside={zoa_fits_nside}, {zoa_fits_footprint.sum()} / {len(zoa_fits_footprint)} "
              f"pixels in footprint = {zoa_fits_footprint.sum()*hp.nside2pixarea(zoa_fits_nside, degrees=True):.1f} deg^2)",
              file=sys.stderr)
    elif args.zoa_parametric:
        print("Using parametric Galactic-latitude ZoA cut "
              f"(b_min={args.zoa_b_min}, bulge_b_min={args.zoa_bulge_b_min}, "
              f"bulge_l_max={args.zoa_bulge_l_max}) -- note this is LESS accurate than the "
              "default (no cut): see the module docstring.", file=sys.stderr)
    else:
        print("No explicit Galactic/ZoA cut applied (default) -- the basic Ks-band quality "
              "cuts alone already reproduce ~99.99% of the paper's footprint; see the module "
              "docstring if you want --zoa-parametric or --zoa-mask-fits instead.",
              file=sys.stderr)

    dtype_map = {c: "float64" for c in NUMERIC_COLS}
    for c in ["glade_no", "pgc_no", "B_flag", "W1_flag", "z_flag", "dist_flag", "Mstar_flag", "obj_type_flag"]:
        dtype_map.pop(c, None)  # keep these as read (strings/ints with possible 'null')

    reader = pd.read_csv(
        args.glade_txt,
        sep=r"\s+",
        header=None,
        names=GLADE_COLUMNS,
        na_values=["null"],
        dtype=str,              # read everything as string first; GLADE+ uses 'null' placeholders freely
        chunksize=args.chunksize,
        engine="c",
    )

    ra_list, dec_list, z_list, K_list, Kerr_list, zerr_list = [], [], [], [], [], []
    n_read = n_kept = 0

    for i, chunk in enumerate(reader):
        n_read += len(chunk)

        for c in ["ra", "dec", "K", "K_err", "z_helio", "z_cmb", "z_err", "dist_flag"]:
            chunk[c] = pd.to_numeric(chunk[c], errors="coerce")

        sel = filter_chunk(chunk, require_K=not args.allow_missing_K,
                            exclude_quasars=not args.keep_quasars,
                            apply_zoa=apply_zoa,
                            zoa_b_min=args.zoa_b_min,
                            zoa_bulge_b_min=args.zoa_bulge_b_min,
                            zoa_bulge_l_max=args.zoa_bulge_l_max,
                            zoa_fits_nside=zoa_fits_nside,
                            zoa_fits_footprint=zoa_fits_footprint)
        if args.z_max is not None:
            sel = sel.loc[sel["z_cmb"].to_numpy() <= args.z_max]

        n_kept += len(sel)
        ra_list.append(sel["ra"].to_numpy())
        dec_list.append(sel["dec"].to_numpy())
        z_list.append(sel["z_cmb"].to_numpy())
        K_list.append(sel["K"].to_numpy())
        Kerr_list.append(sel["K_err"].to_numpy())
        zerr_list.append(sel["z_err"].to_numpy())

        print(f"  chunk {i}: read {n_read:>12,} rows, kept {n_kept:>10,} so far", file=sys.stderr)

    ra = np.concatenate(ra_list)
    dec = np.concatenate(dec_list)
    z = np.concatenate(z_list)
    K = np.concatenate(K_list)
    K_err = np.concatenate(Kerr_list)
    z_err = np.concatenate(zerr_list)

    print(f"Total: read {n_read:,} rows, kept {len(ra):,} ({len(ra)/n_read:.1%}) before dedup", file=sys.stderr)

    n_before_dedup = len(ra)
    if not args.no_dedup:
        keep = dedup_catalog(ra, dec, z, K, K_err=K_err,
                              radius_arcsec=args.dedup_radius_arcsec,
                              dz_rel_max=args.dedup_dz_rel,
                              dK_max=args.dedup_dk_mag)
        ra, dec, z, K, K_err, z_err = ra[keep], dec[keep], z[keep], K[keep], K_err[keep], z_err[keep]
        n_dedup_removed = n_before_dedup - len(ra)
        print(f"Dedup ({args.dedup_radius_arcsec:.1f} arcsec, dz/(1+z)<{args.dedup_dz_rel}, "
              f"dK<{args.dedup_dk_mag} mag): removed {n_dedup_removed:,} residual duplicate "
              f"entries -> {len(ra):,} galaxies   (paper Table 1: 9.9e5, i.e. 985,000-994,999)",
              file=sys.stderr)
    else:
        n_dedup_removed = 0

    # --- summary stats, for direct comparison against arXiv:2605.27227 Table 1 ---
    # (GLADE+ Ks-BAND row: Num. of Galaxies = 9.9e5, Sky Coverage = 37201 deg^2, z_med = 0.08)
    z_median = float(np.median(z)) if len(z) else float("nan")

    NSIDE_COV = 128  # matches mth_map_GLADEplus_bandK_nside128_...fits already shipped with this repo
    npix = hp.nside2npix(NSIDE_COV)
    theta = np.radians(90.0 - dec)
    phi = np.radians(ra)
    pix = hp.ang2pix(NSIDE_COV, theta, phi, nest=False)
    n_occupied_pix = len(np.unique(pix)) if len(pix) else 0
    pixel_area_deg2 = hp.nside2pixarea(NSIDE_COV, degrees=True)
    sky_coverage_deg2 = n_occupied_pix * pixel_area_deg2

    print(f"Median z_cmb: {z_median:.4f}   (paper Table 1: z_med = 0.08)", file=sys.stderr)
    print(f"Sky coverage (nside={NSIDE_COV}, pixels with >=1 galaxy): {sky_coverage_deg2:.0f} deg^2"
          f"   (paper Table 1: 37201 deg^2)", file=sys.stderr)

    # CHIMERA.data.load_galaxy_catalog's default call (units='rad', used
    # everywhere in CHIMERA, e.g. CHIMERA.catalog.catalog.precompute_p_cat)
    # unconditionally applies np.deg2rad() to whatever is stored here -- i.e.
    # it is designed assuming ra_gal/dec_gal are stored in DEGREES on disk, and
    # does the deg->rad conversion itself. (Confirmed via CHIMERA.utils.angles
    # .find_pix_RAdec, which documents its ra/dec inputs as radians -- that is
    # only consistent if load_galaxy_catalog's default conversion is a real
    # deg->rad step, not a no-op.) So we must store plain degrees here, NOT
    # pre-convert to radians -- an earlier version of this script did the
    # conversion here too, which double-converted downstream and silently
    # shrunk every RA/Dec by a factor of 180/pi.
    n_zerr_missing = int(np.sum(~np.isfinite(z_err) | (z_err <= 0)))
    print(f"z_err: {len(z_err) - n_zerr_missing:,}/{len(z_err):,} galaxies have a usable "
          f"per-galaxy value from GLADE+ col 32; {n_zerr_missing:,} are missing/non-positive "
          "and will fall back to CHIMERA's flat `[catalog].z_err * (1+z)` at precompute_p_cat "
          "time (see CHIMERA.catalog.catalog.precompute_p_cat).", file=sys.stderr)

    with h5py.File(args.output, "w") as f:
        f.create_dataset("ra_gal", data=ra)
        f.create_dataset("dec_gal", data=dec)
        f.create_dataset("z_cgal", data=z)
        # Per-galaxy redshift uncertainty straight from GLADE+ col 32 ("z_err"
        # in the schema table above) -- NaN/non-positive where GLADE+ itself
        # doesn't give one. `CHIMERA.data.load_galaxy_catalog` picks this up
        # automatically (it loads every dataset present in the file, not just
        # its default `parameters` list), and
        # `CHIMERA.catalog.catalog.precompute_p_cat` uses it per-galaxy where
        # finite/positive, falling back to the TOML-configured flat
        # `z_err * (1+z)` only for the entries missing one here. Previously
        # this script read z_err from the raw file but never saved it, so
        # EVERY galaxy silently used the flat fallback regardless of whether
        # GLADE+ actually had a real measurement.
        f.create_dataset("z_err", data=z_err)
        # Extra columns, not required by load_galaxy_catalog's default `parameters`
        # list but useful for luminosity weighting / further quality cuts.
        f.create_dataset("K_mag", data=K)
        f.create_dataset("K_mag_err", data=K_err)
        f.attrs["source"] = "GLADE+ (glade.elte.hu), Ks-band selected"
        f.attrs["n_total_glade_rows"] = n_read
        f.attrs["n_selected"] = len(ra)
        f.attrs["n_selected_before_dedup"] = n_before_dedup
        f.attrs["dedup_applied"] = bool(not args.no_dedup)
        f.attrs["dedup_n_removed"] = n_dedup_removed
        f.attrs["dedup_radius_arcsec"] = args.dedup_radius_arcsec
        f.attrs["dedup_dz_rel_max"] = args.dedup_dz_rel
        f.attrs["dedup_dk_mag_max"] = args.dedup_dk_mag
        f.attrs["z_median"] = z_median
        f.attrs["sky_coverage_deg2"] = sky_coverage_deg2
        f.attrs["sky_coverage_nside"] = NSIDE_COV
        f.attrs["zoa_mask_applied"] = bool(apply_zoa)
        f.attrs["zoa_mode"] = ("fits-footprint" if args.zoa_mask_fits is not None
                                else "parametric-galactic-cut" if args.zoa_parametric
                                else "none")
        if args.zoa_parametric:
            f.attrs["zoa_b_min_deg"] = args.zoa_b_min
            f.attrs["zoa_bulge_b_min_deg"] = args.zoa_bulge_b_min
            f.attrs["zoa_bulge_l_max_deg"] = args.zoa_bulge_l_max
        if args.zoa_mask_fits is not None:
            f.attrs["zoa_mask_fits_path"] = args.zoa_mask_fits

    print(f"Wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
