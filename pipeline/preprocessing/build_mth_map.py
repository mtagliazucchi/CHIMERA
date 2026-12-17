#!/usr/bin/env python
"""Build the GLADE+ K-band m_thr map the way icarogw does (icarogw/catalog.py), from CHIMERA's own flat catalog.

icarogw recipe (calculate_mthr_pixelated_files + initialize_icarogw_catalog):
  1. catalog pixelised at nside_pix (64); only galaxies with finite ra/dec/z/z_err/K enter.
  2. m_thr of a pixel = percentile (50) of K over ALL galaxies of the nside_mthr (32) parent cell.
  3. a galaxy is 'valid' if K <= m_thr(parent), zmax>zmin (z -/+ 3 z_err, clipped to [1e-6, zcut]).
  4. a pixel enters the map only if it has >= 1 valid galaxy; otherwise m_thr = -inf (pure background, 0 in the FITS).
The result is written as nside-128 RING FITS (exact 0.0 = no coverage), same format as the shipped Zenodo maps.

Usage: python build_mth_map.py glade_plus_ks_catalog.h5 mth_map_chimera_icarogwrecipe_nside128.fits
"""
import sys, argparse
import numpy as np, healpy as hp, h5py


def build_mth_map(ra, dec, z, z_err, K, nside_pix=64, nside_mthr=32, percentile=50., nsigma=3., zcut=10., nside_out=128):
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(z) & np.isfinite(z_err) & np.isfinite(K)
    ra, dec, z, z_err, K = ra[ok], dec[ok], z[ok], z_err[ok], K[ok]
    th, ph = np.deg2rad(90. - dec), np.deg2rad(ra)          # catalog is in degrees
    par = hp.ang2pix(nside_mthr, th, ph)
    pix = hp.ang2pix(nside_pix, th, ph)
    mthr_par = np.full(hp.nside2npix(nside_mthr), -np.inf)
    order = np.argsort(par); u, st = np.unique(par[order], return_index=True); en = np.r_[st[1:], len(order)]
    for c, a, b in zip(u, st, en):
        mthr_par[c] = np.percentile(K[order[a:b]], percentile)
    zmin = np.maximum(z - nsigma * z_err, 1e-6); zmax = np.minimum(z + nsigma * z_err, zcut)
    valid = (zmax > zmin) & (K <= mthr_par[par])
    pix_valid = np.zeros(hp.nside2npix(nside_pix), bool); pix_valid[np.unique(pix[valid])] = True
    t, p = hp.pix2ang(nside_pix, np.arange(hp.nside2npix(nside_pix)))
    mthr_pix = np.where(pix_valid, mthr_par[hp.ang2pix(nside_mthr, t, p)], 0.)
    t, p = hp.pix2ang(nside_out, np.arange(hp.nside2npix(nside_out)))
    return mthr_pix[hp.ang2pix(nside_pix, t, p)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("catalog"); ap.add_argument("out")
    ap.add_argument("--nside_pix", type=int, default=64); ap.add_argument("--nside_mthr", type=int, default=32)
    ap.add_argument("--percentile", type=float, default=50.)
    a = ap.parse_args()
    with h5py.File(a.catalog, "r") as f:
        ra, dec, z, ze, K = [f[k][:] for k in ("ra_gal", "dec_gal", "z_cgal", "z_err", "K_mag")]
    m = build_mth_map(ra, dec, z, ze, K, a.nside_pix, a.nside_mthr, a.percentile)
    hp.write_map(a.out, m, overwrite=True, dtype=np.float64)
    print("wrote %s  covered fraction %.4f  median m_thr %.3f" % (a.out, np.mean(m != 0), np.median(m[m != 0])))
