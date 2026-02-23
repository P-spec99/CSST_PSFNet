import os
import torch
import numpy as np
from ImagePT2d_iccd_ImagePOS import ImagePT_iccd_ImagePOS
import logging
from collections import defaultdict
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error
import warnings
from astropy.io import fits
warnings.filterwarnings("ignore", category=UserWarning)
from load_data import *
from config import *
from psf_shape_meas_plot import *
from enum import Enum
import time 

class TrainingMode(Enum):
    PRETRAIN = "pretrain"
    FINETUNE = "finetune" 
    DOMAIN_ADAPT = "domain_adapt"
    

iccd_positions = {
        6: (0, "y1"), 7: (1, "i1"), 8: (2, "g1"), 9: (3, "r1"),
        11: (5, "z1"), 12: (6, "NUV1"), 13: (7, "NUV2"), 14: (8, "u1"),
        15: (9, "y2"), 16: (10, "y3"), 17: (11, "u2"), 18: (12, "NUV3"),
        19: (13, "NUV4"), 20: (14, "z2"), 22: (16, "r2"),
        23: (17, "g2"), 24: (18, "i2"), 25: (19, "y4")
    }
filter_CenWave = {
    "NUV": 2888, "u": 3592, "g": 4820, "r": 6181, "i": 7640, "z": 8955, "y": 9584,
    "GU": 3310, "GV": 5248, "GI": 7770
}
def get_subplot_pos(iccd):
    """为每个CCD分配固定的子图位置"""
    pos_map = {
        6:1, 7:2, 8:3, 9:4,
        11:6, 12:7, 13:8, 14:9, 15:10,
        16:11, 17:12, 18:13, 19:14, 20:15, 
        22:17, 23:18, 24:19, 25:20
    }
    return pos_map.get(iccd, 1)

def load_model(model_path, device, mode=TrainingMode.PRETRAIN):
    model = ImagePT_iccd_ImagePOS().to(device)
    checkpoint = torch.load(model_path, map_location=device)
    required_keys = ['model_state_dict', 'optimizer_state_dict', 'config', 'epoch', 'val_loss']
    for key in required_keys:
        if key not in checkpoint:
            raise ValueError(f"检查点缺少必要字段: {key}")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    checkpoint_info = {
        'epoch': checkpoint['epoch'],
        'val_loss': checkpoint['val_loss'],
        'config': checkpoint['config'],
        'mode': checkpoint.get('mode', mode.value), 
        'optimizer_state': checkpoint['optimizer_state_dict']
    }
    return model, checkpoint_info

def cal_psnr_ssim_rmse(true_psf, recon_psf):      
    true_norm = (true_psf - true_psf.min()) / (true_psf.max() - true_psf.min())
    recon_norm = (recon_psf - recon_psf.min()) / (recon_psf.max() - recon_psf.min())
    rmse = np.sqrt(mean_squared_error(true_norm, recon_norm))
    psnr = peak_signal_noise_ratio(true_norm, recon_norm, data_range=1.0)
    ssim = structural_similarity(true_norm.squeeze(), recon_norm.squeeze(), 
                               data_range=1.0, win_size=3)
    return psnr, ssim, rmse

def save_psf_metrics(all_metrics, save_dir):
    metrics_dir = os.path.join(save_dir, 'stat')
    os.makedirs(metrics_dir, exist_ok=True)
    header = "ICCD   PSNR (dB)    SSIM      RMSE"
    separator = '-' * 50
    lines = [
        "PSF Reconstruction Metrics (Summary)",
        '=' * 50,
        header,
        separator
    ]
    
    for iccd in sorted([k for k in all_metrics.keys() if isinstance(k, int)]):
        avg = all_metrics[iccd]['avg']  # (psnr, ssim, rmse)
        lines.append(
            f"{iccd:<6d}  {avg[0]:<10.4f}  {avg[1]:<10.4f}  {avg[2]:<10.6f}"
        )
    
    if 'overall' in all_metrics:
        overall = all_metrics['overall']['avg']
        lines.append(separator)
        lines.append(
            f"{'Overall':<6}  {overall[0]:<10.6f}  {overall[1]:<10.6f}  {overall[2]:<10.6f}"
        )
        lines.append('=' * 50)

    summary_file = os.path.join(metrics_dir, 'psnr_ssim_rmse_summary.txt')
    with open(summary_file, 'w') as f:
        f.write('\n'.join(lines))
    
    all_data = []
    for iccd in sorted([k for k in all_metrics.keys() if isinstance(k, int)]):
        data = all_metrics[iccd]
        n_psfs = len(data['obj_id'])
        ccd_col = np.full(n_psfs, iccd, dtype=np.int32)
        sort_idx = np.lexsort((data['obj_id'], ccd_col))
        combined = np.column_stack((
            ccd_col,
            np.array(data['obj_id'], dtype=np.int64),
            np.array(data['x_pos'], dtype=np.float64),
            np.array(data['y_pos'], dtype=np.float64),
            np.array(data['all_psnr'], dtype=np.float64),
            np.array(data['all_ssim'], dtype=np.float64),
            np.array(data['all_rmse'], dtype=np.float64)
        ))[sort_idx]
        
        all_data.append(combined)

    if all_data:
        final_array = np.vstack(all_data)
        header = "CCD_ID OBJ_ID X_IMAGE Y_IMAGE PSNR(dB) SSIM RMSE"
        full_file = os.path.join(metrics_dir, 'psnr_ssim_rmse_full_data.txt')
        np.savetxt(
            full_file,
            final_array,
            fmt="%d %d %.3f %.3f %.4f %.6f %.6f",  
            header=header,
            comments=''
        )
    else:
        print("警告: 没有找到完整的PSF指标数据")
    
    print(f"已保存结果到目录: {metrics_dir}")
    print(f"  - 摘要文件: {os.path.basename(summary_file)}")
    print(f"  - 完整数据: {os.path.basename(full_file)}")

def evaluate_model(model, test_loader, fig_save_dir, device):
    reconstructed_psfs = defaultdict(list)
    true_psfs = defaultdict(list)
    stars = defaultdict(list)
    positions = defaultdict(list)
    obj_ids = defaultdict(list) 
    
    all_metrics = {}
    spectrum_dir = os.path.join(fig_save_dir, 'frequency_analysis')
    os.makedirs(spectrum_dir, exist_ok=True)
    metrics_dir = os.path.join(fig_save_dir, 'stat')
    os.makedirs(metrics_dir, exist_ok=True)
    plot_dir = os.path.join(fig_save_dir, 'plot_psf_compare')
    os.makedirs(plot_dir, exist_ok=True)
        
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Reconstructing PSFs", leave=False)):
            x = batch['lr_star'].float().to(device)
            y = batch['hr_psf'].squeeze(1).squeeze(1).float().to(device) 
            
            iccd = torch.tensor(batch['iccd']).clone().to(device)
            position = torch.stack([
                        torch.tensor(batch['x_image'], dtype=torch.float32).to(device),
                        torch.tensor(batch['y_image'], dtype=torch.float32).to(device)
                    ], dim=1)
            position_norm = position / torch.tensor([9216.0, 9272.0]).to(device) 
            reconstructed, _, _  = model(x, iccd, position_norm)

            for i in range(len(y)):
                iccd_val = int(batch['iccd'][i])
                obj_id = batch['obj_id'][i]
                x_pos = batch['x_image'][i]
                y_pos = batch['y_image'][i]
                
                true_psf = y[i].cpu().numpy().squeeze()
                recon_psf = reconstructed[i].cpu().numpy().squeeze()
                star = x[i].cpu().numpy().squeeze()
                psnr, ssim, rmse = cal_psnr_ssim_rmse(true_psf, recon_psf)
                obj_ids[iccd_val].append(obj_id)
                reconstructed_psfs[iccd_val].append(recon_psf)
                true_psfs[iccd_val].append(true_psf)
                stars[iccd_val].append(star)
                positions[iccd_val].append([x_pos, y_pos])
                if iccd_val not in all_metrics:
                    all_metrics[iccd_val] = {
                        'all_psnr': [],
                        'all_ssim': [],
                        'all_rmse': [],
                        'x_pos': [],
                        'y_pos': [],
                        'obj_id': []
                    }
                
                all_metrics[iccd_val]['all_psnr'].append(psnr)
                all_metrics[iccd_val]['all_ssim'].append(ssim)
                all_metrics[iccd_val]['all_rmse'].append(rmse)
                all_metrics[iccd_val]['x_pos'].append(x_pos)
                all_metrics[iccd_val]['y_pos'].append(y_pos)
                all_metrics[iccd_val]['obj_id'].append(obj_id)
    
    for iccd in all_metrics.keys():
        all_metrics[iccd]['avg'] = (
            np.median(all_metrics[iccd]['all_psnr']),
            np.median(all_metrics[iccd]['all_ssim']),
            np.median(all_metrics[iccd]['all_rmse'])
        )
    
    overall_psnr = np.concatenate([all_metrics[iccd]['all_psnr'] for iccd in all_metrics])
    overall_ssim = np.concatenate([all_metrics[iccd]['all_ssim'] for iccd in all_metrics])
    overall_rmse = np.concatenate([all_metrics[iccd]['all_rmse'] for iccd in all_metrics])
    
    all_metrics['overall'] = {
        'avg': (
            np.median(overall_psnr),
            np.median(overall_ssim),
            np.median(overall_rmse)
        ),
        'total_psfs': len(overall_psnr)
    }
    
    save_psf_metrics(all_metrics, fig_save_dir)
    full_data_file = os.path.join(metrics_dir, 'psnr_ssim_rmse_full_data.txt')
    if os.path.exists(full_data_file):
        plot_metrics_from_txt(full_data_file, plot_dir)


    for iccd in stars.keys():
        # Save reconstructed PSFs
        star_hdu = fits.PrimaryHDU()
        stars_cube = np.array(stars[iccd])
        stars_hdu = fits.ImageHDU(data=stars_cube, name='STARS_DATA')
        recon_meta_data = np.array(positions[iccd]) 
        obj_id_array = np.array(obj_ids[iccd])
        cols = [
            fits.Column(name='OBJ_ID', array=obj_id_array, format='K'),
            fits.Column(name='X_IMAGE', array=recon_meta_data[:,0], format='D'),
            fits.Column(name='Y_IMAGE', array=recon_meta_data[:,1], format='D')
        ]
        star_table_hdu = fits.BinTableHDU.from_columns(cols, name='METADATA')
        hdul = fits.HDUList([star_hdu, stars_hdu, star_table_hdu])
        star_save_dir = os.path.join(fig_save_dir, 'stars')
        os.makedirs(star_save_dir, exist_ok=True)
        star_psf_save_path = os.path.join(star_save_dir, f'star_ccd{iccd}.fits')
        hdul.writeto(star_psf_save_path, overwrite=True)
            
    for iccd in reconstructed_psfs.keys():
        primary_hdu = fits.PrimaryHDU()
        recon_psf_cube = np.array(reconstructed_psfs[iccd])
        recon_psf_hdu = fits.ImageHDU(data=recon_psf_cube, name='RECON_PSF')
        recon_meta_data = np.array(positions[iccd]) 
        obj_id_array = np.array(obj_ids[iccd])
        cols = [
            fits.Column(name='OBJ_ID', array=obj_id_array, format='K'),
            fits.Column(name='X_IMAGE', array=recon_meta_data[:,0], format='D'),
            fits.Column(name='Y_IMAGE', array=recon_meta_data[:,1], format='D')
        ]
        recon_table_hdu = fits.BinTableHDU.from_columns(cols, name='METADATA')
        hdul = fits.HDUList([primary_hdu, recon_psf_hdu, recon_table_hdu])
        recon_save_dir = os.path.join(fig_save_dir, 'recon_psfs')
        os.makedirs(recon_save_dir, exist_ok=True)
        recon_psf_save_path = os.path.join(recon_save_dir, f'psf_ccd{iccd}.fits')
        hdul.writeto(recon_psf_save_path, overwrite=True)
        
    for iccd in true_psfs.keys():
        primary_hdu = fits.PrimaryHDU()
        psf_cube = np.array(true_psfs[iccd])
        psf_hdu = fits.ImageHDU(data=psf_cube, name='TRUE_PSF')
        meta_data = np.array(positions[iccd]) 
        obj_id_array = np.array(obj_ids[iccd])
        cols = [
            fits.Column(name='OBJ_ID', array=obj_id_array, format='K'),
            fits.Column(name='X_IMAGE', array=meta_data[:,0], format='D'),
            fits.Column(name='Y_IMAGE', array=meta_data[:,1], format='D')
        ]
        table_hdu = fits.BinTableHDU.from_columns(cols, name='METADATA')
        hdul = fits.HDUList([primary_hdu, psf_hdu, table_hdu])
        save_dir = os.path.join(fig_save_dir, 'true_psfs')
        os.makedirs(save_dir, exist_ok=True)
        psf_save_path = os.path.join(save_dir, f'psf_ccd{iccd}.fits')
        hdul.writeto(psf_save_path, overwrite=True)
    return all_metrics

def test_finetune():
    args = parse_args('test_pre')
    cfg = ConfigLoader(args.config)
    cfg.apply_overrides(args.override)
    cfg.print_config()
    torch.manual_seed(cfg.seed)
    model_path = os.path.join(cfg.finetune.save_path, 'best_finetune_model.pth')
    finetune_test_dir = os.path.join(cfg.finetune.save_path, cfg.finetune_test.save_path) 
    os.makedirs(finetune_test_dir, exist_ok=True) 
    
    logger = setup_logging(
            save_dir="./logs",
            log_file='finetune_test',
            console_level=logging.INFO,
            file_level=logging.DEBUG,
            fmt={
                'file': '%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s',
                'console': '[%(levelname)s] %(message)s'
            }
        )
    test_dataset = StarPSFDatasetFromFITS(cfg.finetune_test.data_path, cfg.iccd_lst, cfg.device)
    splitter = DataSplitter(test_dataset, finetune_test_dir)
    test_loader = splitter.create_test_loader()
    splitter._save_test_stats()
    
    model = ImagePT_iccd_ImagePOS().to(cfg.device)
    checkpoint = torch.load(model_path, 
                            map_location=cfg.device, 
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    evaluate_model(model, test_loader, finetune_test_dir, cfg.device)
    
    meas_ccds(finetune_test_dir + '/true_psfs', cfg.iccd_lst, finetune_test_dir + '/meas_truePSFs.fits')
    meas_ccds(finetune_test_dir + '/recon_psfs', cfg.iccd_lst, finetune_test_dir + '/meas_reconPSFs.fits')   
    save_delta_stats(
        finetune_test_dir + "/meas_truePSFs.fits",
        finetune_test_dir + "/meas_reconPSFs.fits",
        finetune_test_dir + "/stat")

    plot_test_finetune(cfg.finetune_test.psfex_dir, 
                       os.path.join(cfg.finetune.pretrained_model_dir, cfg.finetune_test.save_path), 
                       finetune_test_dir)

   
def test():
    total_time1 = time.time()
    
    args = parse_args('test')
    cfg = ConfigLoader(args.config)
    cfg.apply_overrides(args.override)
    cfg.print_config()

    torch.manual_seed(cfg.seed)     
    logger = setup_logging(
            save_dir="./logs",
            log_file= 'test',
            console_level=logging.INFO,
            file_level=logging.DEBUG,
            fmt={
                'file': '%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s',
                'console': '[%(levelname)s] %(message)s'
            }
        )
    
    model_path = os.path.join(cfg.pre_train.save_path, 'last_safe_model.pth')
    test_save_dir = os.path.join(cfg.pre_train.save_path, cfg.test.save_path)
    os.makedirs(test_save_dir, exist_ok=True)
        
    test_dataset = StarPSFDatasetFromFITS(cfg.test.data_path, cfg.iccd_lst, cfg.device)
    splitter = DataSplitter(test_dataset, test_save_dir)
    test_loader = splitter.create_test_loader()
    splitter._save_test_stats()
    
    model = ImagePT_iccd_ImagePOS().to(cfg.device)
    checkpoint = torch.load(model_path, 
                            map_location=cfg.device, 
                            weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    evaluate_model(model, test_loader, test_save_dir, cfg.device) 
    total_time2 = time.time()
    elapsed_time = int(total_time2 - total_time1)
    print(f"Total time {elapsed_time}s")
    time_log_path = os.path.join(test_save_dir, "runtime.txt")
    with open(time_log_path, "w") as f:
        f.write(f"Total runtime: {elapsed_time} seconds\n")
    
    meas_ccds(test_save_dir + '/true_psfs', cfg.iccd_lst, test_save_dir + '/meas_truePSFs.fits')
    meas_ccds(test_save_dir + '/recon_psfs', cfg.iccd_lst, test_save_dir + '/meas_reconPSFs.fits')   
    save_delta_stats(
        test_save_dir + "/meas_truePSFs.fits",
        test_save_dir + "/meas_reconPSFs.fits",
        test_save_dir + "/stat")        

if __name__ == "__main__":
    test()
    # test_finetune()
    
    
 




