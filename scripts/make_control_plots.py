#!/usr/bin/env python3
"""Control plots of the zoom simulations, read straight from the production snapshots.

Per halo and snapshot (PNG in <outdir>/<plot>/h<nr>_<plot>_snap<NNN>.png):
  dm           projected dark-matter mass; top row the hydro runs, bottom row the DM-only
               runs (<dm>_DM). Same large-scale structure in every column = same ICs.
  temperature  gas temperature map (maximum per pixel, or --tmap mean for the
               mass-weighted mean)
  density      gas surface density map
  phase        gas phase diagram, log10(density) vs log10(T)
Every figure has one column per DM model and one colour scale shared by all models.

The region is a square of --region ckpc (converted with h=0.6774 to ckpc/h) centred on
the main halo of the reference run (--ref-dm), taken from the halo-index CSV. Snapshots
before the first indexed one use the centre of the first indexed snapshot. The region is
cut in x and y only (full depth along z).

Usage:
    python make_control_plots.py --index halo_index_auto.csv --halos 46 --snaps 100
    python make_control_plots.py --index halo_index_auto.csv --plots phase temperature
"""

import argparse
import glob
import os

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from scipy.stats import binned_statistic_2d

H = 0.6774
POS = ["Xc", "Yc", "Zc"]
DMS = ["wdm03d5", "wdm05", "wdm07d5", "wdm10", "cdm"]
PLOTS = ["dm", "temperature", "density", "phase"]
PHASE_RANGE = [[-14, 1], [1, 8]]     # log10(density in code units), log10(T [K])


def read_top(path, n):
    """First n rows of an AHF_halos file; column names without the '(n)' suffix."""
    with open(path) as f:
        names = [x.split("(")[0] for x in f.readline().lstrip("#").split()]
    return pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, names=names, nrows=n)


def centre_of(analysis, halo, nr, index, ref_dm, snap):
    """Main-halo position [ckpc/h] of the reference run at the indexed snapshot nearest to snap."""
    sub = index[(index["halo_nr"] == nr) & (index["dm"] == ref_dm)]
    if sub.empty:
        raise SystemExit(f"halo {nr}: no rows for {ref_dm} in the index")
    s = int(sub["snap"].iloc[(sub["snap"] - snap).abs().argmin()])
    idx = int(sub.loc[sub["snap"] == s, "haloIndex"].iloc[0])
    files = glob.glob(f"{analysis}/{halo}/{ref_dm}/halo/{s:03d}/*.AHF_halos")
    if len(files) != 1:
        raise SystemExit(f"halo {nr}: expected one AHF file for {ref_dm} snap {s}, found {len(files)}")
    return read_top(files[0], idx + 1).iloc[idx][POS].to_numpy(float)


def load_type(f, pt, centre, half, extra=()):
    """Particles of type pt inside the square (x, y) around centre, periodic box."""
    g = f.get(f"PartType{pt}")
    if g is None:
        return None
    box = f["Header"].attrs["BoxSize"]
    d = (g["Coordinates"][:, :2] - centre[:2] + box / 2) % box - box / 2
    m = (np.abs(d) < half).all(axis=1)
    if not m.any():
        return None
    out = {"x": d[m, 0], "y": d[m, 1]}
    out["mass"] = (g["Masses"][:][m] if "Masses" in g
                   else np.full(int(m.sum()), f["Header"].attrs["MassTable"][pt]))
    for k in extra:
        out[k] = g[k][:][m]
    return out


def read_region(files, centre, half, ptypes, extra=()):
    """Concatenate the selected particles of all snapshot files, or None if there are none."""
    parts = []
    for path in files:
        with h5py.File(path, "r") as f:
            for pt in ptypes:
                p = load_type(f, pt, centre, half, extra if pt == 0 else ())
                if p is not None:
                    parts.append(p)
    if not parts:
        return None
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def snapshot_files(runs, halo, dm, snap):
    return sorted(glob.glob(f"{runs}/{halo}/{dm}/snapdir_{snap:03d}/*.hdf5"))


def mass_map(p, half, bins):
    return np.histogram2d(p["x"], p["y"], bins=bins, range=[[-half, half]] * 2,
                          weights=p["mass"])[0]


def temperature_map(g, half, bins, stat):
    rng = [[-half, half]] * 2
    if stat == "max":
        return binned_statistic_2d(g["x"], g["y"], g["Temperature"], statistic="max",
                                   bins=bins, range=rng).statistic
    num = np.histogram2d(g["x"], g["y"], bins=bins, range=rng,
                         weights=g["mass"] * g["Temperature"])[0]
    den = np.histogram2d(g["x"], g["y"], bins=bins, range=rng, weights=g["mass"])[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def plot_maps(rows, maps, half, cmap, label, title, out):
    """rows: list of lists of run names; maps: run name -> 2D array or None."""
    vals = [m[m > 0] for m in maps.values() if m is not None]
    vals = [v for v in vals if v.size]
    if not vals:
        print(f"nothing to plot for {out}")
        return
    norm = LogNorm(min(v.min() for v in vals), max(v.max() for v in vals))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("white")
    fig, axes = plt.subplots(len(rows), len(rows[0]), squeeze=False,
                             figsize=(3.6 * len(rows[0]) + 1, 3.6 * len(rows)))
    for i, row in enumerate(rows):
        for j, name in enumerate(row):
            ax = axes[i, j]
            ax.set_title(name, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])
            m = maps.get(name)
            if m is None:
                ax.text(0.5, 0.5, "MISSING", ha="center", va="center", transform=ax.transAxes)
                ax.set_aspect("equal")
                continue
            im = ax.imshow(np.where(m > 0, m, np.nan).T, origin="lower", cmap=cm, norm=norm,
                           extent=[-half, half, -half, half])
    fig.colorbar(im, ax=axes, label=label, shrink=0.6)
    fig.suptitle(title, fontweight="bold")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_phase(gas, dms, title, out):
    hists = {}
    for dm in dms:
        g = gas.get(dm)
        if g is None:
            hists[dm] = None
            continue
        ok = (g["Density"] > 0) & (g["Temperature"] > 0)
        hists[dm] = np.histogram2d(np.log10(g["Density"][ok]), np.log10(g["Temperature"][ok]),
                                   bins=256, range=PHASE_RANGE)[0]
    vals = [h[h > 0] for h in hists.values() if h is not None]
    vals = [v for v in vals if v.size]
    if not vals:
        print(f"nothing to plot for {out}")
        return
    norm = LogNorm(min(v.min() for v in vals), max(v.max() for v in vals))
    fig, axes = plt.subplots(1, len(dms), squeeze=False, figsize=(3.6 * len(dms) + 1, 4))
    for ax, dm in zip(axes[0], dms):
        ax.set_title(dm, fontweight="bold")
        if hists[dm] is None:
            ax.text(0.5, 0.5, "MISSING", ha="center", va="center", transform=ax.transAxes)
            continue
        im = ax.imshow(np.where(hists[dm] > 0, hists[dm], np.nan).T, origin="lower",
                       cmap="hot", norm=norm, aspect="auto",
                       extent=PHASE_RANGE[0] + PHASE_RANGE[1])
        ax.set_xlabel(r"$\log_{10}(\rho)$ [code units]")
    axes[0, 0].set_ylabel(r"$\log_{10}(T)$ [K]")
    fig.colorbar(im, ax=axes, label="particles", shrink=0.8)
    fig.suptitle(title, fontweight="bold", y=1.04)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="halo_index_auto.csv", help="halo index CSV")
    ap.add_argument("--halos", nargs="+", type=int, default=None,
                    help="halo numbers; default: all in the index")
    ap.add_argument("--dms", nargs="+", default=DMS)
    ap.add_argument("--snaps", nargs="+", type=int, default=[15, 40, 100])
    ap.add_argument("--plots", nargs="+", choices=PLOTS, default=PLOTS)
    ap.add_argument("--ref-dm", default="wdm07d5", help="run whose main halo gives the centre")
    ap.add_argument("--region", type=float, default=8000, help="side length [ckpc]")
    ap.add_argument("--bins", type=int, default=512)
    ap.add_argument("--tmap", choices=["max", "mean"], default="max",
                    help="temperature map: maximum per pixel or mass-weighted mean")
    ap.add_argument("--base-path", default="/shares/feldmann.ics.mnf.uzh")
    ap.add_argument("--runs", default=None, help="default: <base>/Santiago/production_runs")
    ap.add_argument("-o", "--outdir", default="control_plots")
    args = ap.parse_args()

    analysis = f"{args.base_path}/data/FIREbox/zooms/analysis"
    runs = args.runs or f"{args.base_path}/Santiago/production_runs"
    index = pd.read_csv(args.index)
    halos = args.halos or sorted(int(n) for n in index["halo_nr"].unique())
    half = args.region * H / 2                  # ckpc/h
    bin_area = (2 * half / args.bins) ** 2
    gas_plots = [p for p in args.plots if p != "dm"]

    for nr in halos:
        dirs = glob.glob(f"{analysis}/FB15_h{nr}_L11_*")
        if not dirs:
            print(f"no zoom directory for halo {nr}")
            continue
        halo = os.path.basename(dirs[0])
        for snap in args.snaps:
            centre = centre_of(analysis, halo, nr, index, args.ref_dm, snap)
            where = f"halo {nr}, snap {snap:03d}, {args.region / 1000:g} Mpc region"
            tag = f"h{nr}_%s_snap{snap:03d}.png"

            if "dm" in args.plots:
                names = args.dms + [d + "_DM" for d in args.dms]
                maps = {}
                for name in names:
                    files = snapshot_files(runs, halo, name, snap)
                    p = read_region(files, centre, half, (1, 2)) if files else None
                    maps[name] = None if p is None else mass_map(p, half, args.bins)
                plot_maps([args.dms, [d + "_DM" for d in args.dms]], maps, half, "Greys",
                          "DM mass [code units]", f"DM particles: {where}",
                          os.path.join(args.outdir, "dm", tag % "dm"))

            if gas_plots:
                gas = {}
                for dm in args.dms:
                    files = snapshot_files(runs, halo, dm, snap)
                    gas[dm] = (read_region(files, centre, half, (0,), ("Temperature", "Density"))
                               if files else None)
                if "temperature" in gas_plots:
                    maps = {dm: None if g is None else temperature_map(g, half, args.bins, args.tmap)
                            for dm, g in gas.items()}
                    what = "max." if args.tmap == "max" else "mass-weighted mean"
                    plot_maps([args.dms], maps, half, "hot", "T [K]",
                              f"Gas temperature ({what} per pixel): {where}",
                              os.path.join(args.outdir, "temperature", tag % "temperature"))
                if "density" in gas_plots:
                    maps = {dm: None if g is None else mass_map(g, half, args.bins) / bin_area
                            for dm, g in gas.items()}
                    plot_maps([args.dms], maps, half, "hot", "gas surface density [code units]",
                              f"Gas surface density: {where}",
                              os.path.join(args.outdir, "density", tag % "density"))
                if "phase" in gas_plots:
                    plot_phase(gas, args.dms, f"Gas phase diagram: {where}",
                               os.path.join(args.outdir, "phase", tag % "phase"))
            print(f"halo {nr} snap {snap:03d} done")


if __name__ == "__main__":
    main()