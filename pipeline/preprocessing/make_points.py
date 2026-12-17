"""Pick population points from a CHIMERA chain, binned in H0, for the CHIMERA-vs-icarogw likelihood comparison.
usage (from gwtc-dark-sirens/):  python scripts/make_points.py [chain.nc] [out.npz]"""
import sys, numpy as np, xarray as xr
ch = sys.argv[1] if len(sys.argv) > 1 else "results/galcat/gwtc6_bpl3p_darksiren_mthcut_selavg_eps1_kcorr_scaleFree_tempest_final.nc"
out = sys.argv[2] if len(sys.argv) > 2 else "results/galcat/points_mth_eps1.npz"
post = xr.open_dataset(ch, group="posterior", engine="h5netcdf")
d = {k: np.asarray(post[k]).ravel() for k in post.data_vars}
edges = [10, 25, 35, 45, 55, 65, 75, 90, 120]; rng = np.random.default_rng(1); idx = []
for lo, hi in zip(edges[:-1], edges[1:]):
    ii = np.where((d["H0"] >= lo) & (d["H0"] < hi))[0]
    print(f"H0 in [{lo},{hi}): {len(ii)} samples")
    if len(ii): idx += list(rng.choice(ii, min(5, len(ii)), replace=False))
idx = np.array(idx); np.savez(out, **{k: v[idx] for k, v in d.items()}); print(len(idx), "points ->", out)
