#!/usr/bin/env python3
"""Plot the candidate halos of every ambiguous halo, all DM models and snapshots at once.

For each halo that has a row with flag != OK (or an index that differs from --old):
  Both grids have one row per model (CDM first) and one column per snapshot, time
  running left to right, so consecutive snapshots sit next to each other.
  h<nr>_candidates.png  one panel per (model, snapshot): the first N_SHOW halos of the
                        AHF file in the x-y plane. Number = AHF row, blue ring = row
                        chosen by find_main_halo.py, red ring = row in the old CSV,
                        black star = reference position (the halo chosen at the next
                        later snapshot). Panels with flag != OK have a red label.
  h<nr>_images.png      the mock images of the same grid (made with the index used at
                        the time the images were created)

Workflow: decide by eye, put the rows to change into
resources/halo_index_overrides.csv, rerun find_main_halo.py and this script. Start with
the latest snapshot: a choice there steers all earlier snapshots.

Usage:
    python inspect_halos.py --auto halo_index_auto.csv --old halo_index_results.csv
    python inspect_halos.py --halos 46 --dms cdm wdm07d5 --snaps 100 95 90
With --dms/--snaps only those panels are drawn and the file names get a suffix, so the
full grids are not overwritten. The star still comes from all rows.
"""

import argparse
import glob
import os
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

N_SHOW = 5                           # halos shown per AHF file (sorted by mass)
N_READ = 12                          # rows read per file (enough to look up chosen rows)
POS, VEL = ["Xc", "Yc", "Zc"], ["VXc", "VYc", "VZc"]
DM_ORDER = ["cdm", "wdm10", "wdm07d5", "wdm05", "wdm03d5"]
PANEL = 2.4                          # panel size [inch]


def read_top(path, n):
    """First n rows of an AHF_halos file; column names without the '(n)' suffix."""
    with open(path) as f:
        names = [x.split("(")[0] for x in f.readline().lstrip("#").split()]
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, header=None, names=names, nrows=n)
    return df.rename(columns={"Mhalo": "Mvir"})  # zoom files say Mhalo, parent Mvir


@lru_cache(maxsize=None)
def top_rows(path):
    return read_top(path, N_READ)


def ahf_file(analysis, halo, dm, snap):
    files = glob.glob(f"{analysis}/{halo}/{dm}/halo/{snap:03d}/*.AHF_halos")
    return files[0] if len(files) == 1 else None


def reference(analysis, chosen, nr, halo, dm, snap):
    """Position of the halo chosen at the next later snapshot, or None."""
    later = sorted(s for (n, d, s) in chosen if n == nr and d == dm and s > snap)
    if not later:
        return None
    f = ahf_file(analysis, halo, dm, later[0])
    idx = chosen[(nr, dm, later[0])]
    if f is None or idx >= len(top_rows(f)):
        return None
    return top_rows(f).iloc[idx][POS].to_numpy(float)


def label(ax, row):
    """Chosen/old row in the corner; flag in red if it needs a look."""
    old = row["old"]
    text = f"{int(row['haloIndex'])}" + ("" if np.isnan(old) or old == row["haloIndex"]
                                         else f"  (old {int(old)})")
    bad = row["flag"] != "OK"
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=9,
            color="tab:red" if bad else "k", fontweight="bold" if bad else None,
            bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
    if bad:
        ax.text(0.03, 0.03, row["flag"], transform=ax.transAxes, fontsize=7,
                color="tab:red", bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))


def draw_map(ax, top, ref, auto_idx, old_idx):
    pos = top[POS].to_numpy(float)
    mass = top["Mvir"].to_numpy(float)
    x, y = pos[:, 0], pos[:, 1]
    pts = np.column_stack([x, y])
    if ref is not None:
        pts = np.vstack([pts, ref[:2]])
    centre = pts.mean(axis=0)
    half = np.abs(pts - centre).max() * 1.3 + 20
    size = 50 + 300 * mass / mass.max()
    ax.scatter(x, y, s=size, c="lightgrey", edgecolors="k", linewidths=0.5, zorder=2)
    for i in range(len(top)):
        ax.annotate(str(i), (x[i], y[i]), ha="center", va="center", fontsize=8, zorder=4)
    if not np.isnan(old_idx) and int(old_idx) < len(top):
        o = int(old_idx)
        ax.scatter(x[o], y[o], s=size[o] * 2.2, facecolors="none", edgecolors="tab:red",
                   linewidths=1.5, zorder=3)
    a = int(auto_idx)
    if a < len(top):
        ax.scatter(x[a], y[a], s=size[a] * 1.5, facecolors="none", edgecolors="tab:blue",
                   linewidths=2, zorder=3)
    if ref is not None:
        ax.scatter(*ref[:2], marker="*", s=120, c="k", zorder=5)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_aspect("equal")


def draw_image(ax, path):
    if not os.path.exists(path):
        ax.text(0.5, 0.5, "no image", ha="center", va="center", transform=ax.transAxes)
        return
    with fits.open(path) as hdul:
        data = hdul[0].data.copy()
    data[data >= 99] = 50            # masked pixels
    ax.imshow(data, cmap="Greys_r", vmin=20, vmax=50)


def grid(rows, snaps, dms, draw, title, out):
    """One panel per (model, snapshot): rows = models, columns = snapshots (time ->).
    draw(ax, row, snap, dm) fills a panel."""
    fig, axes = plt.subplots(len(dms), len(snaps), squeeze=False,
                             figsize=(PANEL * len(snaps), PANEL * len(dms)))
    for i, dm in enumerate(dms):
        for j, snap in enumerate(snaps):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"snap {snap}", fontweight="bold")
            if j == 0:
                ax.set_ylabel(dm, fontweight="bold")
            if (snap, dm) not in rows.index:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
                continue
            row = rows.loc[(snap, dm)]
            draw(ax, row, snap, dm)
            label(ax, row)
    fig.suptitle(title, fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=80, bbox_inches="tight")
    plt.close(fig)


def inspect_halo(nr, df, halo, analysis, images, chosen, outdir, tag=""):
    rows = df[df["halo_nr"] == nr].set_index(["snap", "dm"])
    snaps = sorted(df.loc[df["halo_nr"] == nr, "snap"].unique())  # oldest first
    present = set(df.loc[df["halo_nr"] == nr, "dm"])
    dms = [d for d in DM_ORDER if d in present] + sorted(present - set(DM_ORDER))

    def draw_cand(ax, row, snap, dm):
        f = ahf_file(analysis, halo, dm, snap)
        if f is None:
            ax.text(0.5, 0.5, "no AHF file", ha="center", va="center", transform=ax.transAxes)
            return
        top = top_rows(f).iloc[:N_SHOW]
        ref = reference(analysis, chosen, nr, halo, dm, snap)
        draw_map(ax, top, ref, row["haloIndex"], row["old"])

    def draw_img(ax, row, snap, dm):
        draw_image(ax, f"{images}/{halo}/{snap:03d}/SB_h{nr}_{dm}_{snap:03d}_LOS00.fits.gz")

    key = "blue ring = auto, red ring = old, star = reference"
    grid(rows, snaps, dms, draw_cand, f"halo {nr}: candidates ({key})",
         os.path.join(outdir, f"h{nr}_candidates{tag}.png"))
    if images:
        grid(rows, snaps, dms, draw_img, f"halo {nr}: mock images (LOS 00)",
             os.path.join(outdir, f"h{nr}_images{tag}.png"))

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auto", default="halo_index_auto.csv", help="output of find_main_halo.py")
    ap.add_argument("--old", default=None, help="old results CSV (differing rows count as ambiguous)")
    ap.add_argument("--halos", nargs="+", type=int, default=None,
                    help="halo numbers; default: all halos with an ambiguous row")
    ap.add_argument("--dms", nargs="+", default=None, help="only these DM models, e.g. wdm07d5 cdm")
    ap.add_argument("--snaps", nargs="+", type=int, default=None,
                    help="only these snapshots, e.g. 100 95 90")
    ap.add_argument("--base-path", default="/shares/feldmann.ics.mnf.uzh")
    ap.add_argument("--images", default=None, help="default: <base>/Santiago/input_images")
    ap.add_argument("-o", "--outdir", default="inspect")
    ap.add_argument("--no-images", action="store_true", help="skip the mock-image grid")
    args = ap.parse_args()

    base = args.base_path
    analysis = f"{base}/data/FIREbox/zooms/analysis"
    images_path = args.images or f"{base}/Santiago/input_images"

    df_halo_index = pd.read_csv(args.auto)
    df_halo_index["old"] = np.nan
    if args.old:
        old = pd.read_csv(args.old)[["halo_nr", "dm", "snap", "haloIndex"]]
        old = old.rename(columns={"haloIndex": "old"})
        df_halo_index = df_halo_index.drop(columns="old").merge(old, on=["halo_nr", "dm", "snap"], how="left")
    chosen = {(int(r.halo_nr), r.dm, int(r.snap)): int(r.haloIndex) for r in df_halo_index.itertuples()}

    # what is plotted; `chosen` keeps all rows because the reference halo of a snapshot
    # is the one chosen at the next later snapshot, even if that one is not plotted
    view = df_halo_index
    tag = ""
    if args.dms:
        view = view[view["dm"].isin(args.dms)]
        tag += "_" + "-".join(args.dms)
    if args.snaps:
        view = view[view["snap"].isin(args.snaps)]
        tag += f"_snap{min(args.snaps)}-{max(args.snaps)}"
    if view.empty:
        raise SystemExit("no rows left after --dms/--snaps; check the values")

    differs = view["old"].notna() & (view["old"] != view["haloIndex"])
    ambiguous = view[(view["flag"] != "OK") | differs]
    halos = args.halos or sorted(int(n) for n in ambiguous["halo_nr"].unique())
    print(f"{len(ambiguous)} ambiguous rows in halos {halos}")

    os.makedirs(args.outdir, exist_ok=True)
    for nr in halos:
        dirs = glob.glob(f"{analysis}/FB15_h{nr}_L11_*")
        if not dirs:
            print(f"no zoom directory for halo {nr}")
            continue
        inspect_halo(nr, view, os.path.basename(dirs[0]), analysis,
                     None if args.no_images else images_path, chosen, args.outdir, tag)
        print(f"halo {nr} done")


if __name__ == "__main__":
    main()