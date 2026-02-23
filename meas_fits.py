
from astropy.io import fits
from astropy.visualization import simple_norm

import matplotlib.pyplot as plt
from glob import glob



iccd_positions = {
    6: (0, "y1"),
    7: (1, "i1"),
    8: (2, "g1"),
    9: (3, "r1"),
    11: (5, "z1"),
    12: (6, "NUV1"),
    13: (7, "NUV2"),
    14: (8, "u1"),
    15: (9, "y2"),
    16: (10, "y3"),
    17: (11, "u2"),
    18: (12, "NUV3"),
    19: (13, "NUV4"),
    20: (14, "z2"),
    25: (19, "y4"),
    24: (18, "i2"),
    23: (17, "g2"),
    22: (16, "r2")
}


filter_CenWave = {
    "NUV": 2888, "u": 3592, "g": 4820, "r": 6181, "i": 7640, "z": 8955, "y": 9584,
    "GU": 3310, "GV": 5248, "GI": 7770
}

    
import os
from astropy.table import Table
from astropy.stats import sigma_clip
from tqdm import trange
import galsim
import numpy as np

from astropy.table import Table, vstack
from tqdm import tqdm


def shape_measure(stamp: np.ndarray, upsampling=False, oversampling=1) -> tuple:
    if upsampling:
        from scipy import ndimage

        # print("Upsampling the image by a factor of 2")
        stamp = ndimage.zoom(stamp, (2, 2), order=3)
        oversampling *= 2
    # else:
        
        # print("Using the original image without upsampling")
    galimage = galsim.Image(stamp, scale=1)
    AM = galsim.hsm.FindAdaptiveMom(galimage, strict=False)

    if AM.moments_sigma <= 0:
        return np.nan, np.nan, np.nan, np.nan, np.nan

    AM_shape = AM.observed_shape
    # r = AM_shape.moments_apr
    # x_centroid = AM.moments_centroid.x - 1
    # y_centroid = AM.moments_centroid.y - 1
    # fwhm_direct = galimage.calculateFWHM(center=AM.moments_centroid)
    fwhm_am = AM.moments_sigma * 2 * np.sqrt(2 * np.log(2))
    # R_AM = AdaptiveMom.moments_sigma * np.sqrt(2)
    e = AM_shape.e  # (sami-major axis / sami-major axis) - 1
    e1 = AM_shape.e1
    e2 = AM_shape.e2
    pa = AM_shape.beta.deg % 180  # in degrees
    return (
        fwhm_am * 0.074 / oversampling,
        e,
        e1,
        e2,
        pa,
    )
    
def meas_single_iccd(data_dir, iccd):
    """
    Process a single ICCD file and return a table with measurements.
    Preserves all objects even if measurements are NaN.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the FITS files
    iccd : int
        ICCD number to process
        
    Returns:
    --------
    astropy.Table
        Table containing measurements for all objects in this ICCD
    dict
        Dictionary with NaN counts per column for this ICCD
    """
    filename = os.path.join(data_dir, f"psf_ccd{iccd}.fits")
    
    with fits.open(filename) as hdu:
        imgs = hdu[1].data
        tab = Table.read(filename, hdu=2)
    
    # Initialize output columns
    n_objs = len(tab)
    result = Table()
    result['iccd'] = np.full(n_objs, iccd, dtype=int)
    result['obj_id'] = tab['obj_id'] if 'obj_id' in tab.columns else np.arange(n_objs)
    result['x_pos'] = tab['X_IMAGE'] if 'X_IMAGE' in tab.columns else np.zeros(n_objs)
    result['y_pos'] = tab['Y_IMAGE'] if 'Y_IMAGE' in tab.columns else np.zeros(n_objs)
    
    # Measurement columns initialized with NaN
    float_cols = ['FWHM', 'e', 'e1', 'e2', 'pa', 
                 'FWHM_4x', 'e_4x', 'e1_4x', 'e2_4x', 'pa_4x']
    for col in float_cols:
        result[col] = np.full(n_objs, np.nan, dtype=float)
    
    # Dictionary to track NaN counts
    nan_counts = {col: 0 for col in float_cols}
    nan_objects = {col: [] for col in float_cols}
    
    # Process each image
    for i in range(n_objs):
        img = imgs[i, :, :]
        current_obj = result['obj_id'][i]
        
        try:
            # Regular measurements
            fwhm, e, e1, e2, pa = shape_measure(img, upsampling=False, oversampling=2)
            result['FWHM'][i] = fwhm
            result['e'][i] = e
            result['e1'][i] = e1
            result['e2'][i] = e2
            result['pa'][i] = pa
            
            # 4x upsampled measurements
            fwhm_4x, e_4x, e1_4x, e2_4x, pa_4x = shape_measure(img, upsampling=True, oversampling=2)
            result['FWHM_4x'][i] = fwhm_4x
            result['e_4x'][i] = e_4x
            result['e1_4x'][i] = e1_4x
            result['e2_4x'][i] = e2_4x
            result['pa_4x'][i] = pa_4x
        except Exception as e:
            # If measurement fails, values remain NaN
            pass
        
        # Update NaN counts for this object
        for col in float_cols:
            if np.isnan(result[col][i]):
                nan_counts[col] += 1
                nan_objects[col].append(current_obj)
    
    return result, nan_counts, nan_objects

def meas_iccds(data_dir, iccd_list, output_filename):
    """
    Process a list of ICCDs and save results to a single sorted FITS table.
    Includes NaN statistics in a separate extension.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing the FITS files
    iccd_list : list of int
        List of ICCD numbers to process
    output_filename : str
        Path to save the output FITS file
    """
    # Process all ICCDs
    tables = []
    all_nan_counts = []
    all_nan_objects = []
    
    for iccd in tqdm(iccd_list, desc="Processing ICCDs"):
        try:
            table, nan_counts, nan_objects = meas_single_iccd(data_dir, iccd)
            tables.append(table)
            all_nan_counts.append(nan_counts)
            all_nan_objects.append(nan_objects)
        except FileNotFoundError:
            print(f"Warning: File for ICCD {iccd} not found in {data_dir}")
            continue
        except Exception as e:
            print(f"Error processing ICCD {iccd}: {str(e)}")
            continue
    
    if not tables:
        raise ValueError("No valid ICCD files were processed")
    
    # Combine all tables and sort by iccd
    combined_table = vstack(tables)
    combined_table.sort(['iccd', 'obj_id'])
    
    # Create NaN statistics table
    nan_stats = Table()
    nan_stats['column'] = list(all_nan_counts[0].keys())
    
    # Calculate total NaN counts across all ICCDs
    total_nan_counts = {col: 0 for col in all_nan_counts[0]}
    for counts in all_nan_counts:
        for col, cnt in counts.items():
            total_nan_counts[col] += cnt
    nan_stats['nan_count'] = [total_nan_counts[col] for col in nan_stats['column']]
    
    # Create a string representation of affected object IDs for each column
    nan_objects_combined = {col: [] for col in all_nan_objects[0]}
    for nobjs in all_nan_objects:
        for col, objs in nobjs.items():
            nan_objects_combined[col].extend(objs)
    
    nan_stats['affected_objects'] = [
        str(objs[:100]) + ('...' if len(objs) > 100 else '') 
        for objs in nan_objects_combined.values()
    ]
    nan_stats['total_objects'] = len(combined_table)
    nan_stats['nan_fraction'] = nan_stats['nan_count'] / nan_stats['total_objects']
    
    # Save to FITS with two extensions
    hdu_primary = fits.PrimaryHDU()
    hdu_measurements = fits.table_to_hdu(combined_table)
    hdu_nan_stats = fits.table_to_hdu(nan_stats)
    
    hdul = fits.HDUList([
        hdu_primary,
        hdu_measurements,
        hdu_nan_stats
    ])
    
    # Set extension names
    hdu_measurements.name = 'MEASUREMENTS'
    hdu_nan_stats.name = 'NAN_STATS'
    
    hdul.writeto(output_filename, overwrite=True)
    
    print(f"Saved results for {len(tables)} ICCDs to {output_filename}")
    print("\nNaN Statistics Summary:")
    nan_stats.pprint(max_width=-1)
    
    return combined_table, nan_stats

def meas_band_stat(tab_psf_t, tab_psf_r, iccd_list, keys, output_dir):
    file_handlers = {}
    for key in keys:
        filename = f"psf_δ{key.lower()}_stat.txt"
        filepath = os.path.join(output_dir, filename)
        file_handlers[key] = open(filepath, 'w')
        file_handlers[key].write("# ICCD count cenwave med accuracy\n")
        
    for iccd in iccd_list:
        _, subband = iccd_positions[iccd]
        band = ''.join(filter(str.isalpha, subband))
        cenwave = filter_CenWave[band]
        
        true_data = tab_psf_t[tab_psf_t['iccd'] == iccd]
        recon_data = tab_psf_r[tab_psf_r['iccd'] == iccd]
        if len(true_data) != len(recon_data):
            print(f"Warning: Star count mismatch for ICCD {iccd} - skipping")
            break
        star_count = len(true_data)
        
        for key in keys:
            true_vals = true_data[key].data.astype(float)
            recon_vals = recon_data[key].data.astype(float)            
            if "FWHM" in key:
                delta = (recon_vals**2 - true_vals**2) / true_vals**2
                # delta -= np.nanmedian(delta)
            elif "e" in key and "e1" not in key and "e2" not in key:
                diff_e1 = recon_data["e1"] - true_data["e1"]
                diff_e2 = recon_data["e2"] - true_data["e2"]
                delta = np.sqrt(diff_e1**2 + diff_e2**2)    
            else:
                delta = recon_vals - true_vals    
                    
            delta = np.asarray(delta)
            valid_data = delta[~np.isnan(delta)]
            if len(valid_data) == 0:
                raise ValueError(f"ICCD {iccd} 参数 {key} 无有效数据")
            
            clip_data = sigma_clip(valid_data, sigma=3, maxiters=5, masked=False)
            delta_med = float(np.median(clip_data))
            delta_std = float(np.std(clip_data))        
        
            file_handlers[key].write(
                f"{iccd} {star_count} {cenwave} {delta_med} {delta_std}\n")
            
    # 关闭所有文件
    for fh in file_handlers.values():
        fh.close()
    
    print(f"差异结果已保存到 {output_dir}")
    print("生成的文件:")
    for key in keys:
        print(f"- psf_δ{key.lower()}_stat.txt")

 
from matplotlib import cm
from scipy.interpolate import griddata

def get_subplot_pos(iccd):
    """为每个CCD分配固定的子图位置"""
    pos_map = {
        6:1, 7:2, 8:3, 9:4, 10:5,
        11:6, 12:7, 13:8, 14:9, 15:10,
        16:11, 17:12, 18:13, 19:14, 20:15,
        21:16, 22:17, 23:18, 24:19, 25:20
    }
    return pos_map.get(iccd, 1)

from matplotlib.gridspec import GridSpec
from scipy.interpolate import griddata

def plot_R_e_distributions(combined_table_t, combined_table_r, stat_columns, output_prefix):

    all_iccds = np.unique(np.concatenate([combined_table_t['iccd'], combined_table_r['iccd']]))
    
    for col in stat_columns:
        for plot_type in ['True', 'Recon', 'residual']:
            # 创建6行5列的图形
            fig = plt.figure(figsize=(16, 20))
            gs = GridSpec(6, 5, figure=fig, wspace=0, hspace=0)
            fig.subplots_adjust()
            
            
            if col == 'FWHM':
                dif_title = r"$δR^2/R^2$"
                T_name = 'R (True)'
                R_name = 'R (Recon)'
                
            elif col == 'FWHM_4x':
                dif_title = r"$δR^2/R^2 (x4)$"
                T_name = 'R_4x (True)'
                R_name = 'R_4x (Recon)'
                
            elif col =='e1' or col == 'e2':
                dif_title = fr"δ{col}"
            elif col =='e1_4x' or col == 'e2_4x':
                dif_title = fr"δ{col} (x4)"

            elif col == 'e':
                dif_title = fr"δe"
            elif col == 'e_4x':
                dif_title = fr"δe (x4)"

            else:
                dif_title = fr"δ{col}"
                
            # 设置标题和颜色映射
            title_map = {
                'True': T_name if col.startswith('FWHM') else f'{col} (True)',
                'Recon': R_name if col.startswith('FWHM') else f'{col} (Recon)',
                'residual': dif_title
            }
            fig.suptitle(title_map[plot_type], fontsize=16, y=0.9)
            
            all_data = []
            has_valid_data = False
            
            for iccd in all_iccds:
                pos = get_subplot_pos(iccd)
                row = (pos - 1) // 5
                col_pos = (pos - 1) % 5
                ax = fig.add_subplot(gs[row, col_pos])
                # ax = fig.add_subplot(4, 5, get_subplot_pos(iccd))
                
                try:
                    # 提取数据
                    mask_t = combined_table_t['iccd'] == iccd
                    mask_r = combined_table_r['iccd'] == iccd
                    tab_t = combined_table_t[mask_t]
                    tab_r = combined_table_r[mask_r]
                    
                    # 创建网格
                    grid_x, grid_y = np.meshgrid(
                        np.linspace(0, 9216, 30),
                        np.linspace(0, 9232, 30)
                    )
                    
                    # 处理不同绘图类型
                    if plot_type == 'True':
                        z = griddata(
                            (tab_t["x_pos"], tab_t["y_pos"]),
                            tab_t[col],
                            (grid_x, grid_y),
                            method="nearest"
                        )
                        z = np.where(np.isnan(z), np.nanmedian(z), z)
                        z3d = z.reshape(30, 30).T
                        norm = simple_norm(z3d, "linear", percent=95)
                    elif plot_type == 'Recon':
                        z = griddata(
                            (tab_r["x_pos"], tab_r["y_pos"]),
                            tab_r[col],
                            (grid_x, grid_y),
                            method="nearest"
                        )
                        z = np.where(np.isnan(z), np.nanmedian(z), z)
                        z3d = z.reshape(30, 30).T
                        norm = simple_norm(z3d, "linear", percent=95)

                    else:  # difference
                        # 确保使用匹配的数据点
                        common_ids = np.intersect1d(tab_t['obj_id'], tab_r['obj_id'])
                        if len(common_ids) == 0:
                            raise ValueError("没有共同的对象ID")
                        
                        mask_t = np.isin(tab_t['obj_id'], common_ids)
                        mask_r = np.isin(tab_r['obj_id'], common_ids)
                        tab_t_common = tab_t[mask_t]
                        tab_r_common = tab_r[mask_r]
                        
                        # 计算差异
                        z_t = tab_t_common[col]
                        z_r = tab_r_common[col]
                        
                        if col.startswith('FWHM'):
                            valid_mask = (z_t != 0) & (~np.isnan(z_t)) & (~np.isnan(z_r))
                            
                            d = np.full_like(z_t, np.nan)
                            d[valid_mask] = (z_r[valid_mask]**2 - z_t[valid_mask]**2)/z_t[valid_mask]**2
                            d -= np.nanmedian(d)
                        elif col == 'e':
                            d = np.sqrt((tab_r_common['e1'] - tab_t_common['e1'])**2 + 
                                        (tab_r_common['e2'] - tab_t_common['e2'])**2)
                        else:
                            d = z_r - z_t
                            
                        z = griddata(
                            (tab_t_common["x_pos"], tab_t_common["y_pos"]),
                            d,
                            (grid_x, grid_y),
                            method="nearest"
                            )
                        z = np.where(np.isnan(z), np.nanmedian(z), z)
                        z3d = z.reshape(30, 30).T
                        norm = simple_norm(z3d, "linear", vmin=np.median(z) - 0.02, vmax=np.median(z) + 0.02)

                    if np.all(np.isnan(z)):
                        raise ValueError("插值结果全为NaN")
                    
                    all_data.append(z)
                    has_valid_data = True
                    
                    # 绘制图像
                    im = ax.imshow(z, origin='lower', norm=norm, cmap=cm.viridis)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    
                except Exception as e:
                    print(f"ICCD {iccd} 错误: {str(e)}")
                    ax.set_axis_off()
                    
            cax = fig.add_axes([0.92, 0.5, 0.01, 0.25])        
            cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), cax)
            cbar.ax.tick_params(labelsize=16)

            plt.savefig(os.path.join(output_prefix, f'{col}_{plot_type}.png'), dpi=300)
            plt.close()


if __name__ == "__main__":
    iccd_list = [6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 24, 25]
    data_dir = '/nfs020/nis/ppwang/PSF_recon/ImagePT/PSFEx_results/SNR200_set1'

    tab_psf_t, _ = meas_iccds(data_dir + '/true_psfs', iccd_list, 
                              os.path.join(data_dir, 'meas_truePSFs.fits'))
    tab_psf_r, _ = meas_iccds(data_dir + '/recon_psfs', iccd_list, 
                              os.path.join(data_dir, 'meas_reconPSF.fits'))

    output_dir = os.path.join(data_dir, 'band_stats')
    os.makedirs(output_dir, exist_ok=True)    
    stat_columns = ["FWHM", "e", "e1", "e2", "FWHM_4x", "e_4x", "e1_4x", "e2_4x"]
    meas_band_stat(tab_psf_t, tab_psf_r, iccd_list, stat_columns, output_dir)
    
    output_prefix  = os.path.join(data_dir, 'plot')
    os.makedirs(output_prefix, exist_ok=True)    
    plot_R_e_distributions(tab_psf_t, tab_psf_r, stat_columns, output_prefix)
    
    