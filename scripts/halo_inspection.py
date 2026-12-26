import pandas as pd
import numpy as np
import os
from astropy.io import fits
import astropy
import matplotlib.pyplot as plt
from pNbody import Nbody
import glob
import h5py
from scipy.stats import binned_statistic_2d
import gc

def plot_all_imgs(halo: str, dm_models: list,snaps: list, los=0):

    halo_nr = halo.split('_')[1]
    fig, axes = plt.subplots(len(snaps), len(dm_models), figsize=(15, 30))
    plt.tight_layout()
    for row, snap in enumerate(snaps):
        for col, dm in enumerate(dm_models):
            ax = axes[row, col]
            path = f'{input_imgs_path}/{halo}/{snap}/SB_{halo_nr}_{dm}_{snap}_LOS{los:02d}.fits.gz'
            
            if not os.path.exists(path):
                ax.text(0.5, 0.5, 'MISSING', ha='center', va='center', transform=ax.transAxes)
                ax.set_facecolor('red')
            else:
                data = fits.open(path)[0].data
                data_display = data.copy()
                data_display[data_display >= 99] = 50
                ax.imshow(data_display, cmap='Greys_r', vmin=20, vmax=50)
            
            ax.axis('off')
            
            # Column titles (DM models) on top row
            if row == 0:
                ax.set_title(dm, fontsize=12, fontweight='bold', pad=5)
            
            # Row titles (snapshots) on left column
        # Get the y position of the middle of each row
        ax = axes[row, 0]
        y = ax.get_position().y0 + ax.get_position().height / 2
        fig.text(0.03, y, f'snap {snap}', fontsize=11, fontweight='bold',
                ha='left', va='center', rotation=90)

    plt.subplots_adjust(left=0.06)  # make room for row labels

    plt.suptitle(f'Halo {halo_nr} — all DM models and snapshots (LOS {los:02d})', 
                fontsize=14, fontweight='bold', y=1.005)
    halos_img = 'halo_images'
    outfile = f'halo_{halo_nr}_images_LOS{los:02d}.png'
    output_path = os.path.join(output_path_base,halos_img ,outfile)
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    # plt.show()

def DM_LSS_hist(dm_models, snap, halo,region=8000):
    """halo = 'FB15_h51_L11_r4_p12'"""

    halo_int_nr =int(halo_nr.replace('h',''))
    print('halo_int_nr:', halo_int_nr)
    print('snap:', snap, 'snap type:', type(snap) )
    if snap < 60:
        ahf_path = glob.glob(f'/shares/feldmann.ics.mnf.uzh/data/FIREbox/zooms/analysis/{halo}/wdm07d5/halo/060/*halos')[0]  # Just to get the center
        mask_index = (df_HaloIndex['halo_nr']== halo_int_nr) & (df_HaloIndex['snap']==60) & (df_HaloIndex['dm']=='wdm07d5') #We just want to get the approxiamte center, it will be ~the same for all dm models
    else:
        ahf_path= glob.glob(f'/shares/feldmann.ics.mnf.uzh/data/FIREbox/zooms/analysis/{halo}/wdm07d5/halo/{snap:03d}/*halos')[0]
        # df_HaloIndex = pd.read_csv('halo_index_results.csv')
        mask_index = (df_HaloIndex['halo_nr']== halo_int_nr) & (df_HaloIndex['snap']==snap) & (df_HaloIndex['dm']=='wdm07d5') #We just want to get the approxiamte center, it will be ~the same for all dm models
    
    print('ahf_path:', ahf_path)
    print('mask_index shape:', mask_index.shape)
    df = pd.read_csv(ahf_path, sep='\t')

    haloIndex = df_HaloIndex[mask_index]['haloIndex'].values#[0]
    print(haloIndex)
    center = df.iloc[haloIndex, 5:8].values.reshape(3,)
    print(f'Halo center: {center} ckpc/h, shape: {center.shape}')
    print(df_HaloIndex.dtypes)
    print(df_HaloIndex[['halo_nr', 'snap', 'dm']].head(10))
    h = 0.6774
    region_size = region * h  # ckpc/h
    half = region_size / 2


    # --- First pass: collect all histograms to find global vmin/vmax ---
    histograms = {}
    for dm in dm_models:
        snap_dir = f'{production_runs_path}/{halo}/{dm}/snapdir_{snap:03d}'
        snap_files = glob.glob(f'{snap_dir}/*.hdf5')
        if not snap_files:
            histograms[dm] = None
            continue

        all_pos = []
        all_mass = []
        for snap_file in snap_files:
            with h5py.File(snap_file, 'r') as f:
                # PartType1
                if 'PartType1' in f:
                    pos = f['PartType1']['Coordinates'][:]
                    if 'Masses' in f['PartType1']:
                        mass = f['PartType1']['Masses'][:]
                    else:
                        mass_per_part = f['Header'].attrs['MassTable'][1]
                        mass = np.ones(len(pos)) * mass_per_part
                    all_pos.append(pos)
                    all_mass.append(mass)

                # PartType2
                if 'PartType2' in f:
                    pos2 = f['PartType2']['Coordinates'][:]
                    if 'Masses' in f['PartType2']:
                        mass2 = f['PartType2']['Masses'][:]
                    else:
                        mass_per_part2 = f['Header'].attrs['MassTable'][2]
                        mass2 = np.ones(len(pos2)) * mass_per_part2
                    all_pos.append(pos2)
                    all_mass.append(mass2)
                

        if not all_pos:
            histograms[dm] = None
            continue

        pos_all = np.concatenate(all_pos, axis=0)
        mass_all = np.concatenate(all_mass, axis=0)

        # Select particles in region
        mask = (
            (np.abs(pos_all[:,0] - center[0]) < half) &
            (np.abs(pos_all[:,1] - center[1]) < half)
        )
        pos_sel = pos_all[mask]
        mass_sel = mass_all[mask]
        print(f'{dm}: {len(pos_sel)} particles in region')

        # Compute histogram
        h2d, xedges, yedges = np.histogram2d(
            pos_sel[:,0] - center[0],
            pos_sel[:,1] - center[1],
            bins=512,
            range=[[-half, half], [-half, half]],
            weights=mass_sel
        )
        histograms[dm] = (h2d, xedges, yedges)
    return histograms

def DM_LSS_vmin_max(histograms):
    # --- Compute global vmin/vmax ---
    vmin = np.inf
    vmax = -np.inf
    for dm, result in histograms.items():
        if result is None:
            continue
        h2d, _, _ = result
        positive = h2d[h2d > 0]
        if len(positive) > 0:
            vmin = min(vmin, positive.min())
            vmax = max(vmax, h2d.max())

    print(f'Global vmin: {vmin:.3e}, vmax: {vmax:.3e}')
    # norm = plt.matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    return vmin, vmax

def DM_LSS_plot(histograms,vmin, vmax, snap, region=8000):
    h = 0.6774
    region_size = region * h  # ckpc/h
    # --- Second pass: plot with shared color scale ---
    n=len(histograms.keys())
    norm = plt.matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
    fig, axes = plt.subplots(int(n/2), 2, figsize=(10, 5*n/2))
    fig.subplots_adjust(top=0.8)
    for ax, dm in zip(axes.flatten(), histograms.keys()):
        if histograms[dm] is None:
            ax.text(0.5, 0.5, 'MISSING', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(dm)
            continue

        h2d, xedges, yedges = histograms[dm]
        im = ax.pcolormesh(xedges, yedges, h2d.T, cmap='Greys', norm=norm)
        ax.set_title(dm, fontweight='bold')
        ax.set_xlabel('x [ckpc/h]')
        ax.set_ylabel('y [ckpc/h]')
        ax.set_aspect('equal')

    # Shared colorbar
    # fig.colorbar(im, ax=axes.ravel().tolist(), label='Mass [code units]', shrink=0.6)

    plt.suptitle(f'Halo {halo_nr} — DM particles — {region_size/h/1000:.0f} Mpc region — snap {snap:03d}',
                fontweight='bold', y=1.01)
    plt.tight_layout()

    DM_LSS_repo = 'dm_lss'
    outfile = f'{halo_nr}_lss_{region/1000}Mpc_{snap:03d}.png'
    output_path = os.path.join(output_path_base,DM_LSS_repo ,outfile)
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    # plt.show()    

def TandD_hist(dm_models, snap, halo, bins=512, region=8000):
    """ halo = 'FB15_h51_L11_r4_p12' """
    halo_int_nr =int(halo_nr.replace('h',''))
    if snap < 60:
        ahf_path= glob.glob(f'/shares/feldmann.ics.mnf.uzh/data/FIREbox/zooms/analysis/{halo}/wdm07d5/halo/060/*halos')[0]  # Just to get the center
        mask_index = (df_HaloIndex['halo_nr']== halo_int_nr) & (df_HaloIndex['snap']==60) & (df_HaloIndex['dm']=='wdm07d5') #We just want to get the approxiamte center, it will be ~the same for all dm models
    else:
        ahf_path= glob.glob(f'/shares/feldmann.ics.mnf.uzh/data/FIREbox/zooms/analysis/{halo}/wdm07d5/halo/{snap:03d}/*halos')[0]
        # df_HaloIndex = pd.read_csv('halo_index_results.csv')
        mask_index = (df_HaloIndex['halo_nr']== halo_int_nr) & (df_HaloIndex['snap']==snap) & (df_HaloIndex['dm']=='wdm07d5') #We just want to get the approxiamte center, it will be ~the same for all dm models

    df = pd.read_csv(ahf_path, sep='\t')

    haloIndex = df_HaloIndex[mask_index]['haloIndex'].values#[0]
    center = df.iloc[haloIndex, 5:8].values.reshape(3,)
    print(f'Halo center: {center} ckpc/h')

    h = 0.6774
    region_size = region * h  # ckpc/h
    half = region_size / 2
    # Bin area in physical units
    bin_size = region_size / bins  # ckpc/h per bin
    bin_area = bin_size**2         # (ckpc/h)²

    # --- First pass: collect all histograms to find global vmin/vmax ---
    histograms = {}
    for dm in dm_models:
        snap_dir = f'{production_runs_path}/{halo}/{dm}/snapdir_{snap:03d}'
        snap_files = glob.glob(f'{snap_dir}/*.hdf5')
        if not snap_files:
            histograms[dm] = None
            continue

        all_pos = []
        all_mass = []
        all_temp = []
        all_dens = []

        for snap_file in snap_files:
            with h5py.File(snap_file, 'r') as f:
                if 'PartType0' in f:
                    temp = f['PartType0']['Temperature'][:]
                    dens = f['PartType0']['Density'][:]
                    pos = f['PartType0']['Coordinates'][:]
                    if 'Masses' in f['PartType0']:
                        mass = f['PartType0']['Masses'][:]
                    else:
                        mass_per_part = f['Header'].attrs['MassTable'][1]
                        mass = np.ones(len(pos)) * mass_per_part

                    
                    all_pos.append(pos)
                    all_mass.append(mass)
                    all_temp.append(temp)
                    all_dens.append(dens)

        if not all_pos:
            histograms[dm] = None
            continue

        pos_all = np.concatenate(all_pos, axis=0)
        mass_all = np.concatenate(all_mass, axis=0)
        temp_all = np.concatenate(all_temp, axis=0)
        dens_all = np.concatenate(all_dens, axis=0)

        # Select particles in region
        mask = (
            (np.abs(pos_all[:,0] - center[0]) < half) &
            (np.abs(pos_all[:,1] - center[1]) < half)
        )
        pos_sel = pos_all[mask]
        mass_sel = mass_all[mask]
        temp_sel = temp_all[mask]
        
        dens_sel = dens_all[mask]
        print(f'{dm}: {len(pos_sel)} particles in region')

        # Compute histogram
        T_result = binned_statistic_2d(
            pos_sel[:,0] - center[0],
            pos_sel[:,1] - center[1],
            temp_sel,
            bins=bins,
            statistic='max',
            range=[[-half, half], [-half, half]],
        )
        M_result = binned_statistic_2d(
            pos_sel[:,0] - center[0],
            pos_sel[:,1] - center[1],
            mass_sel,
            bins=512,
            statistic='sum',
            range=[[-half, half], [-half, half]],
        )
        histograms[dm] = (T_result, M_result, pos_sel, mass_sel, temp_sel, dens_sel)

    return histograms

def TandD_vmin_max(histograms, bins=512, region=8000):
    h = 0.6774
    region_size = region * h  # ckpc/h
    half = region_size / 2
    # Bin area in physical units
    bin_size = region_size / bins  # ckpc/h per bin
    bin_area = bin_size**2         # (ckpc/h)²
    # --- Compute global vmin/vmax ---
    Tmin = np.inf
    Dmin = np.inf
    Tmax = -np.inf
    Dmax = -np.inf
    for dm, result in histograms.items():
        if result is None:
            continue

        Temp = result[0].statistic
        positive = Temp[np.isfinite(Temp) & (Temp > 0)]
        if len(positive) > 0:
            Tmin = min(Tmin, positive.min())
            Tmax = max(Tmax, positive.max())

        surface_density = result[1].statistic / bin_area
        positiveD = surface_density[np.isfinite(surface_density) & (surface_density > 0)]
        if len(positiveD) > 0:
            Dmin = min(Dmin, positiveD.min())
            Dmax = max(Dmax, positiveD.max())
    limits = (Tmin,Tmax, Dmin, Dmax)
    return limits

def TandD_plot(histograms, limits,snap, region=8000, bins=512):
    h = 0.6774
    region_size = region * h  # ckpc/h
    half = region_size / 2
    # Bin area in physical units
    bin_size = region_size / bins  # ckpc/h per bin
    bin_area = bin_size**2         # (ckpc/h)²
    Tmin,Tmax, Dmin, Dmax = limits[0], limits[1], limits[2], limits[3]
    T_norm = plt.matplotlib.colors.LogNorm(vmin=Tmin, vmax=Tmax)
    D_norm = plt.matplotlib.colors.LogNorm(vmin=Dmin, vmax=Dmax)

    # --- Second pass: plot with shared color scale ---
    # Temperature Plot:
    fig, axes = plt.subplots(1, len(histograms.keys()), figsize=(15, 5))

    for ax, dm in zip(axes.flatten(), histograms.keys()):
        if histograms[dm] is None:
            ax.text(0.5, 0.5, 'MISSING', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(dm)
            continue

        results = histograms[dm][0]
        im = ax.pcolormesh(results.x_edge, results.y_edge, results.statistic.T, cmap='hot', norm=T_norm)
        ax.set_title(dm, fontweight='bold')
        # ax.set_xlabel('x [ckpc/h]')
        # ax.set_ylabel('y [ckpc/h]')
        ax.set_aspect('equal')
    axes[0].set_ylabel('y [ckpc/h]')
    # axes[1].set_xlabel('x [ckpc/h]') 
    axes[round(len(histograms.keys())/2)].set_xlabel('x [ckpc/h]')
    for i in range(len(histograms.keys())-1):
        axes[i+1].set_yticks([])

    plt.suptitle(f'Halo {halo_nr} - Max. Temperature per Bin - {region/1000} Mpc region - snap {snap:03d}', fontweight='bold')
    fig.colorbar(im, ax=axes.ravel().tolist(), label='Temp. [K]', shrink=0.6)
    repo = 'gas_temperature'
    outfile = f'{halo_nr}_Temp_{region/1000}Mpc_{snap:03d}.png'
    output_path = os.path.join(output_path_base,repo ,outfile)
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    # plt.show()

    # Surface Density Plot:
    figD, axesD = plt.subplots(1, len(dm_models), figsize=(15, 5))
    for ax, dm in zip(axesD.flatten(), dm_models):
        if histograms[dm] is None:
            ax.text(0.5, 0.5, 'MISSING', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(dm)
            continue

        results = histograms[dm][1]
        imD = ax.pcolormesh(results.x_edge, results.y_edge, results.statistic.T/bin_area, cmap='hot', norm=D_norm)
        ax.set_title(dm, fontweight='bold')
        # ax.set_xlabel('x [ckpc/h]')
        # ax.set_ylabel('y [ckpc/h]')
        ax.set_aspect('equal')
    axesD[0].set_ylabel('y [ckpc/h]')
    axesD[round(len(histograms.keys())/2)].set_xlabel('x [ckpc/h]')
    for i in range(len(histograms.keys())-1):
        axesD[i+1].set_yticks([])
    plt.suptitle(f'Halo {halo_nr} - Surface Density - {region/1000} Mpc region - snap {snap:03d}', fontweight='bold')
    figD.colorbar(imD, ax=axesD.ravel().tolist(), label='Density [code units]', shrink=0.6)
    repo = 'gas_density'
    outfile = f'{halo_nr}_density_{region/1000}Mpc_{snap:03d}.png'
    output_path = os.path.join(output_path_base,repo ,outfile)
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    # plt.show()

def phasediagram_plot(histograms, snap, region=8000):
    fig, axes = plt.subplots(1, len(histograms.keys()), figsize=(5*len(histograms.keys()), 5))

    for ax, dm in zip(axes, histograms.keys()):
        res = histograms[dm]
        if res is None:                       # <- new: model has no snapshot here
            ax.text(0.5, 0.5, 'MISSING', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(dm)
            continue
        dens_sel = res[5]
        temp_sel = res[4]
        h = ax.hist2d(np.log10(dens_sel), 
                    np.log10(temp_sel),
                    bins=256,
                    cmap='hot',
                    norm=plt.matplotlib.colors.LogNorm())
        ax.set_xlabel(r'$\log_{10}(\rho)$')
        ax.set_ylabel(r'$\log_{10}(T)$ [K]')
        ax.set_title(dm, fontweight='bold')
        ax.set_xlim(-14, 1)   # same x range for all
        ax.set_ylim(1, 8)     # same y range for all

    plt.suptitle(f'Halo {halo_nr} - Phase diagram — snap {snap:03d}', fontweight='bold')
    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
    fig.colorbar(h[3], cax=cbar_ax, label='Counts')
    plt.subplots_adjust(right=0.90)  # make room for colorbar
    repo = 'phasediagrams'
    outfile = f'{halo_nr}_phasediag_{region/1000}Mpc_{snap:03d}.png'
    output_path = os.path.join(output_path_base,repo ,outfile)
    plt.savefig(output_path, dpi=250, bbox_inches='tight')
    plt.close()
    # plt.show()

output_path_base = '/shares/feldmann.ics.mnf.uzh/Santiago/control_plots'
input_imgs_path = '/shares/feldmann.ics.mnf.uzh/Santiago/input_images'
production_runs_path = '/shares/feldmann.ics.mnf.uzh/Santiago/production_runs'
for sub in ['dm_lss', 'gas_temperature', 'gas_density', 'phasediagrams']:
    os.makedirs(os.path.join(output_path_base, sub), exist_ok=True)

snaps_4_images = ['060', '063','066', '069', '072', '075', '080', '085', '090', '095', '100']
snaps = [15, 40, 100]
dm_models_DM = ['wdm03d5', 'wdm03d5_DM', 'wdm05', 'wdm05_DM', 'wdm07d5', 'wdm07d5_DM', 'wdm10', 'wdm10_DM', 'cdm', 'cdm_DM']
dm_models = ['wdm03d5', 'wdm05', 'wdm07d5', 'wdm10', 'cdm']

halos = sorted(os.listdir(input_imgs_path))

df_HaloIndex = pd.read_csv('/shares/feldmann.ics.mnf.uzh/Santiago/Thesis/halo_index_results.csv')
for halo in halos:
    halo_nr = halo.split('_')[1]
    halo_int = int(halo_nr.replace('h',''))
    print(f'Processing Halo h{halo_int}')
    # if halo_int < 42:   # already processed up to 42
    #     continue
    #all images of the halos, for all our relevant snaps and dm models
    # plot_all_imgs(halo, dm_models, snaps_4_images)
    for snap in snaps:
        #DM LSS - Plots
        DM_hist = DM_LSS_hist(dm_models_DM,snap, halo=halo)
        vmin, vmax = DM_LSS_vmin_max(DM_hist)
        DM_LSS_plot(DM_hist, vmin, vmax, snap)
        del DM_hist # Delete memory
        gc.collect()
        plt.close('all')

        #Temperature and Surface Density - Plots
        TD_hist = TandD_hist(dm_models, snap, halo=halo)
        limits = TandD_vmin_max(TD_hist)
        TandD_plot(TD_hist,limits, snap)

        # Phasediagram (T vs. D)
        phasediagram_plot(TD_hist, snap)   
        del TD_hist
        gc.collect()
        plt.close('all')     
        print(f'Halo {halo}, snap {snap} done!')

