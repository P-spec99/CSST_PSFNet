import os
import torch
import torch.optim as optim
from tqdm import tqdm
from ImagePT2d_iccd_ImagePOS import ImagePT_iccd_ImagePOS
import numpy as np
import matplotlib
matplotlib.use('Agg')  
import logging
import shutil
import math
from load_data import *
from config import *
from datetime import datetime
from typing import Dict, Tuple, List
import time 
import traceback

def print_full_traceback():
    import sys
    exc = sys.exc_info()[1]
    traceback.print_exception(*sys.exc_info())
    

class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device, logger):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger
        self.scaler = torch.amp.GradScaler(enabled=config.get('use_amp', False)) 
        
        self._setup_optimizer()
        self._setup_trackers()
        self._setup_directories()
        self._setup_scheduler()    
        self.start_time = time.time()
        self.epoch_times = []
        self.fisher_matrix = None  
        self.fisher_computed = False  
        
    def compute_fisher_matrix(self, dataloader, samples=1000):
        fisher = {n: torch.zeros_like(p, device='cpu') for n,p in self.model.named_parameters()}
        
        self.model.train()
        for i, batch in enumerate(tqdm(dataloader, desc="Computing Fisher")):
            if i >= samples: 
                break
            x, y, iccd, position = self._process_batch(batch)
            self.model.zero_grad()
            outputs,mu,log_var = self.model(x, iccd, position)
            loss = self.model.loss_function(outputs, y, mu, log_var, 0)
            loss['total'].backward()
            
            for name, param in self.model.named_parameters():
                if param.grad is not None:
                    fisher[name] += param.grad.pow(2).cpu() / samples
                    
        self.fisher_matrix = fisher
        self.fisher_computed = True
        return fisher        

    def _setup_optimizer(self):
        self.optimizer = optim.Adam([
            {'params': [p for n,p in self.model.named_parameters() if 'scale' not in n]},
        ], lr=1e-3)
    
    
    def _setup_scheduler(self):
        self.scheduler = None
        self.logger.info("使用自定义学习率调整策略")
        
    def _setup_trackers(self):
        self.train_losses = []
        self.val_losses = []
        self.train_loss_components = []
        self.val_loss_components = []
        self.best_val_loss = float('inf')
        self.best_train_loss = float('inf')
        self.no_improve_count = 0
        self.best_early_stop_loss = float('inf')
        self.saved_epochs = []

    def _setup_directories(self):
        self.save_dir = self.config['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        
        
        self.safe_checkpoint_path = os.path.join(self.config['save_dir'], "last_safe_model.pth")

    def _adjust_learning_rate(self, epoch):
        warmup_epochs = self.config.get('warmup_epochs', 10)
        base_lr = self.config.get('lr', 1e-3)
        min_lr = self.config.get('min_lr', 1e-6)

        if epoch < warmup_epochs:
            lr = base_lr * (0.3 + 0.7*(epoch+1)/warmup_epochs)
            
        elif epoch < self.config['num_epochs'] * 0.5: 
            progress = (epoch - warmup_epochs) / (self.config['num_epochs'] * 0.5 - warmup_epochs)
            lr = base_lr * 0.5 * (1 + math.cos(math.pi * progress))
        
        elif epoch < self.config['num_epochs'] * 0.8:  
            decay_power = self.config.get('lr_decay_power', 0.85) 
            lr = base_lr * 0.5 * (decay_power ** (epoch - self.config['num_epochs']*0.5))
        
        else:  
            lr = max(min_lr, base_lr * 0.5 * 0.1 ** ((epoch - self.config['num_epochs']*0.8)/20))
        
        if self.val_losses and len(self.val_losses) > 3:
            if self.val_losses[-1] > np.mean(self.val_losses[-4:-1]):
                lr *= 0.7
                self.logger.info(f"动态衰减学习率至 {lr}")

        lr = max(lr, min_lr)
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        return lr
    
    def _save_scale_factors(self, epoch: int, scales: List[float], timestamps: List[float]) -> None:
        save_path = os.path.join(self.save_dir, f'scale_epoch{epoch}.txt')
        try:
            with open(save_path, 'w') as f:
                f.write(f"# Position Scale Factor Log (Epoch {epoch})\n")
                f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Total batches: {len(scales)}\n")
                f.write("# Columns: BatchIdx, Timestamp, ScaleValue\n")
                
                for i, (scale, timestamp) in enumerate(zip(scales, timestamps)):
                    elapsed_time = timestamp - timestamps[0] if timestamps else 0
                    f.write(f"{i} {elapsed_time:.2f} {scale:.6f}\n")
        except Exception as e:
            self.logger.error(f"Failed to save scale factors: {str(e)}")

    def _setup_loss_trackers(self) -> Dict[str, float]:
        """初始化损失跟踪器"""
        return {
            'recon': 0.0,
            'kld': 0.0
        }
        
    def _process_batch(self, batch: Dict) -> Tuple:
        x = batch['lr_star'].float().clone().to(self.device)
        y = batch['hr_psf'].float().clone().to(self.device)

        iccd = torch.tensor(batch['iccd']).clone().to(self.device)
        position = torch.stack([
            torch.tensor(batch['x_image'], dtype=torch.float32).to(self.device),
            torch.tensor(batch['y_image'], dtype=torch.float32).to(self.device)
        ], dim=1)
        position = position / torch.tensor([9216.0, 9272.0]).to(self.device) 
        return x, y, iccd, position


    def _train_epoch(self, epoch: int) -> Tuple[float, Dict]:
        self.model.train()
        train_loss = 0.0 
        epoch_samples = 0
        loss_components = self._setup_loss_trackers()
        grad_accum_steps = self.config.get('grad_accum_steps', 1)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}", 
                          total=len(self.train_loader), leave=False)
        scale_factors = []
        batch_timestamps = []
        
        for i, batch in enumerate(progress_bar):
            try:
                x, y, iccd, position = self._process_batch(batch)
                with torch.amp.autocast(device_type=str(self.device), enabled=self.config.get('use_amp', False)):
                    reconstructed, mu, log_var = self.model(x, iccd, position)
                    loss = self.model.loss_function(reconstructed, y, mu, log_var, epoch)

                loss['total'] = loss['total'] / grad_accum_steps
                self.scaler.scale(loss['total']).backward()
                
                if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(self.train_loader):
                    # 梯度裁剪
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                                 max_norm=self.config.get('max_grad_norm', 0.5))
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                
                batch_size = x.size(0)
                current_loss = loss['total'].item() if torch.is_tensor(loss['total']) else loss['total']
                train_loss += current_loss * batch_size 
                epoch_samples += batch_size
                progress_bar.set_postfix(loss=current_loss * grad_accum_steps)
                
                for key in loss_components:
                    if key in loss:
                        if isinstance(loss[key], torch.Tensor):
                            loss_components[key] += loss[key].item() * batch_size
                        else:
                            loss_components[key] += loss[key] * batch_size  # 直接累加Python标量

                if hasattr(self.model, 'position_encoder'):
                    scale = self.model.position_encoder.scale.item()
                    scale_factors.append(scale)
                    batch_timestamps.append(time.time())
                    
                    self.writer.add_scalar('Debug/position_scale', scale, 
                                        epoch * len(self.train_loader) + i)
                progress_bar.set_postfix(loss=loss['total'].item() * grad_accum_steps)
            except Exception as e:
                self.logger.error(f"Error in training batch {i}: {str(e)}")
                print_full_traceback()  
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
        
        if scale_factors:
            self._save_scale_factors(epoch, scale_factors, batch_timestamps)
        
        avg_train_loss = train_loss / max(epoch_samples, 1)
        for key in loss_components:
            loss_components[key] /= max(epoch_samples, 1)
            
        return avg_train_loss, loss_components
    
    def _validate_epoch(self, epoch: int) -> Tuple[float, Dict, Tuple]:
        self.model.eval()
        val_loss = 0.0
        val_samples = 0
        loss_components = self._setup_loss_trackers()
        originals = []
        reconstructions = []
        iccd_list = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                try:
                    x, y, iccd, position = self._process_batch(batch)
                    
                    with torch.amp.autocast(device_type=str(self.device), enabled=self.config.get('use_amp', False)):
                        reconstructed, mu, log_var = self.model(x, iccd, position)
                        loss = self.model.loss_function(reconstructed, y, mu, log_var, epoch)

                    batch_size = x.size(0)
                    loss_total = loss['total'].item() if torch.is_tensor(loss['total']) else loss['total']
                    val_loss += loss_total * batch_size
                    val_samples += batch_size
                    
                    for key in loss_components:
                        if key in loss:
                            loss_value = loss[key].item() if torch.is_tensor(loss[key]) else loss[key]
                            loss_components[key] += loss_value * batch_size
                except Exception as e:
                    self.logger.error(f"Validation error in batch {batch_idx}: {str(e)}")
                    continue
        
        avg_val_loss = val_loss / max(val_samples, 1)
        for key in loss_components:
            loss_components[key] /= max(val_samples, 1)
        
        return avg_val_loss, loss_components, (originals, reconstructions, iccd_list)


    def _save_checkpoint(self, epoch, average_train_loss, average_val_loss, is_final=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'val_loss': average_val_loss,
            'train_loss': average_train_loss,
            'fisher_matrix': self.fisher_matrix,
            'fisher_samples': len(self.train_loader.dataset) if self.fisher_matrix else 0
        }
        if self.scheduler is not None:
            checkpoint['scheduler_state'] = self.scheduler.state_dict()

        # Always save safe checkpoint if loss improves
        if average_train_loss < self.best_train_loss or is_final:
            torch.save(checkpoint, self.safe_checkpoint_path)

    
    def _update_early_stopping(self, epoch, average_val_loss):
        if epoch < self.config.get('early_stopping_min_epoch', 20):
            return False
        
        if self.no_improve_count >= self.config.get('early_stop_patience', 20):
            self.logger.info("触发 early stop 条件，提前停止训练。")
            return True  # 达到最大无改善次数，触发早停
    
        # 动态早停阈值，训练后期更敏感
        current_threshold = self.config.get('early_stop_threshold', 1e-5) * (
            2.0 if epoch < self.config['num_epochs'] // 3 else 
            1.0 if epoch < self.config['num_epochs'] * 2 // 3 else 
            0.2
        )
    
        # 判断是否有改善
        if average_val_loss < self.best_early_stop_loss - current_threshold:
            self.best_early_stop_loss = average_val_loss
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
            
        return self.no_improve_count >= self.config.get('early_stop_patience', 20)

    def _log_metrics(self, epoch, average_train_loss, average_val_loss, current_lr, 
                    train_loss_components=None, val_loss_components=None):
        self.logger.info(
            f"Epoch [{epoch+1}/{self.config['num_epochs']}], "
            f"Train Loss: {average_train_loss}, "
            f"Val Loss: {average_val_loss}, "
            f"LR: {current_lr:.2e}, "
            f"NoImprove: {self.no_improve_count}/{self.config.get('early_stop_patience', 30)}"
        )
        
    def train(self) -> Dict:
        early_stop_triggered = False
        final_save_loss = 1e-6
        
        self.lr_history = []
        
        for epoch in range(self.config['num_epochs']):
            epoch_start_time = time.time()
            average_train_loss, train_loss_components = self._train_epoch(epoch)
            self.train_losses.append(average_train_loss)
            self.train_loss_components.append(train_loss_components)
            average_val_loss, val_loss_components, image_data = self._validate_epoch(epoch)
            self.val_losses.append(average_val_loss)
            self.val_loss_components.append(val_loss_components)
            epoch_time = time.time() - epoch_start_time
            self.epoch_times.append(epoch_time)
            current_lr = self._adjust_learning_rate(epoch)
            self.lr_history.append(current_lr)
            should_stop = self._update_early_stopping(epoch, average_val_loss)
            if should_stop and not early_stop_triggered:
                self.logger.warning(f"首次触发早停条件 (epoch {epoch})")
                early_stop_triggered = True
                continue  
            elif should_stop and early_stop_triggered:
                self.logger.info("最终早停触发，终止训练")
                break
            
            if average_val_loss < final_save_loss:
                self.logger.info("Loss 已达到终极精调阈值，保存并退出训练。")
                self.compute_fisher_matrix(self.train_loader)
                self._save_checkpoint(epoch, average_train_loss,average_val_loss,is_final=True)
                break

            if (epoch + 1) % self.config.get('checkpoint_interval', 50) == 0:
                self._save_checkpoint(epoch, average_train_loss, average_val_loss)

            self._log_metrics(epoch, average_train_loss, average_val_loss, current_lr,
                                train_loss_components, val_loss_components)
               
        total_time = time.time() - self.start_time
        self.logger.info(f"Training completed in {total_time:.2f} seconds")
        self.logger.info(f"Average epoch time: {np.mean(self.epoch_times):.2f} seconds") 
        
def main():
    args = parse_args('pre_train')
    cfg = ConfigLoader(args.config)
    cfg.apply_overrides(args.override)
    cfg.print_config()

    torch.manual_seed(cfg.seed)
    
    logger = setup_logging(
            save_dir="./logs",
            console_level=logging.INFO,
            file_level=logging.DEBUG,
            fmt={
                'file': '%(asctime)s | %(levelname)-8s | %(module)s:%(lineno)d | %(message)s',
                'console': '[%(levelname)s] %(message)s'
            }
        )
    

    logger.info("****** Initializing Dataset ******")
    dataset = StarPSFDatasetFromFITS(cfg.pre_train.data_path, 
                                     cfg.iccd_lst, cfg.device)
    
    logger.info("****** Splitting Dataset ******")
    splitter = DataSplitter(dataset, cfg.pre_train.save_path)

    train_loader, val_loader = splitter.create_train_val_loaders(
        batch_size=16,
        val_ratio=0.2
    )
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    
    
    pretrain_config = {
        'save_dir': cfg.pre_train.save_path,  
        'num_epochs': cfg.pre_train.epochs, 
        'lr': cfg.pre_train.lr,  
        'weight_decay': cfg.pre_train.weight_decay,
        'min_lr': cfg.pre_train.min_lr,
        'early_stop_patience': cfg.pre_train.early_stop_patience,
        'early_stop_threshold': cfg.pre_train.early_stop_threshold,
        'checkpoint_interval': cfg.pre_train.checkpoint_interval,
        'warmup_epochs': cfg.pre_train.warmup_epochs
    }
    

    logger.info("Initializing model...")
    model = ImagePT_iccd_ImagePOS().to(cfg.device)  
    cfg.total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {cfg.total_params}")
    
    pre_trainer = Trainer(model, train_loader, val_loader, pretrain_config, cfg.device, logger)    
    pre_trainer.train()    

if __name__ == "__main__":
    main()
    
    
    
    
    
