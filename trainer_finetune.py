import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
import os
import logging
from ImagePT2d_iccd_ImagePOS import ImagePT_iccd_ImagePOS
from load_data import *
import re
import time
import traceback
from config import *

def print_full_traceback():
    import sys
    exc = sys.exc_info()[1]
    traceback.print_exception(*sys.exc_info())

class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True


class DefocusFinetuner:
    def __init__(self, model, train_loader, val_loader, config, device, logger, checkpoint=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.logger = logger
        self.scaler = torch.amp.GradScaler(enabled=config.get('use_amp', False)) 

        if checkpoint:
            self.model.load_state_dict(checkpoint['model_state'])
            self.fisher_matrix = checkpoint.get('fisher_matrix', None)
            self.original_params = {n: p.clone() for n, p in self.model.named_parameters()}
            
            if self.fisher_matrix:
                for k, v in self.fisher_matrix.items():
                    if isinstance(v, torch.Tensor):
                        self.fisher_matrix[k] = v.to(self.device)
            
            self.logger.info("Loaded pretrained weights for Fine-tune.")
            self.logger.info(f"Loaded from epoch: {checkpoint.get('epoch', 'unknown')}")
            self.logger.info(f"Pretrained val loss: {checkpoint.get('val_loss', 'unknown')}")
        else:
            self.fisher_matrix = None
            self.original_params = {n: p.clone() for n, p in self.model.named_parameters()}
            self.logger.warning("No checkpoint provided. Training from scratch.")

        freeze_layers = config.get('freeze_layers', None)
        if freeze_layers:
            self._apply_freeze(freeze_layers)

        self._setup_optimizer()
        self._setup_trackers()
        self._setup_directories()
        self._setup_scheduler()
        
        self.start_time = time.time()
        self.epoch_times = []

        self.loss_weights = config.get('loss_weights', {
            "kld": 0.01,
            "ewc": 10.0,
            "edge": 0.1,
            "freq": 0.05
        })

    def _setup_optimizer(self):
        base_lr = self.config.get('lr', 2e-5) 
        param_groups = []
        if hasattr(self.model, 'position_encoder'):
            pos_params = list(self.model.position_encoder.parameters())
            if pos_params:
                param_groups.append({
                    'params': pos_params,
                    'lr': base_lr * 0.1,  
                    'name': 'position_encoder'
                })
        
        other_params = [p for n, p in self.model.named_parameters() 
                       if p.requires_grad and not n.startswith('position_encoder')]
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': base_lr,
                'name': 'other'
            })
        
        self.optimizer = torch.optim.AdamW(
            param_groups if param_groups else filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=base_lr,
            weight_decay=self.config.get('weight_decay', 1e-6)
        )

    def _setup_scheduler(self):
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=self.config.get('scheduler_patience', 3), 
            min_lr=self.config.get('min_lr', 1e-7)
        )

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
        self.early_stopper = EarlyStopping(
            patience=self.config.get('early_stop_patience', 10),
            min_delta=self.config.get('early_stop_threshold', 1e-5)
        )

    def _setup_directories(self):
        self.save_dir = self.config['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
        self.safe_checkpoint_path = os.path.join(self.save_dir, "best_finetune_model.pth")

    def _apply_freeze(self, freeze_layers):
        frozen_params, trainable_params = 0, 0
        if hasattr(freeze_layers, '__dict__'):
            freeze_dict = freeze_layers.__dict__
        elif hasattr(freeze_layers, '_asdict'): 
            freeze_dict = freeze_layers._asdict()
        elif isinstance(freeze_layers, dict):
            freeze_dict = freeze_layers
        else:
            try:
                freeze_dict = dict(freeze_layers)
            except:
                self.logger.error(f"Cannot convert freeze_layers to dict: {type(freeze_layers)}")
                return
        
        for name, param in self.model.named_parameters():
            param.requires_grad = True
            for module_name, num_layers in freeze_dict.items():
                if name.startswith(f"{module_name}."):
                    layer_num = self._extract_layer_number(name)
                    if layer_num is not None and layer_num < num_layers:
                        param.requires_grad = False
            if param.requires_grad:
                trainable_params += param.numel()
            else:
                frozen_params += param.numel()
        
        self.logger.info(f"Trainable params: {trainable_params:,}")
        self.logger.info(f"Frozen params: {frozen_params:,}")
        self.logger.info(f"Trainable ratio: {trainable_params/(trainable_params+frozen_params)*100:.2f}%")

    def _extract_layer_number(self, name):
        match = re.search(r'\.(\d+)\.', name)
        return int(match.group(1)) if match else None

    def _process_batch(self, batch):
        x = batch['lr_star'].float().clone().to(self.device) 
        y = batch['psfex_psf'].float().clone().to(self.device)
        
        iccd = torch.tensor(batch['iccd']).clone().to(self.device)
        position = torch.stack([
            torch.tensor(batch['x_image'], dtype=torch.float32).to(self.device),
            torch.tensor(batch['y_image'], dtype=torch.float32).to(self.device)
        ], dim=1) / torch.tensor([9216.0, 9272.0]).to(self.device)
        return x, y, iccd, position

    def _setup_loss_trackers(self):
        return {
            'recon': 0.0,
            'kld': 0.0,
            'ewc': 0.0,
            'edge': 0.0,
            'freq': 0.0
        }

    def train(self):
        best_val_loss = float('inf')
        for epoch in range(self.config.get('epochs', 20)):
            epoch_start_time = time.time()
        
            if self.config.get('warmup_epochs', 0) and epoch < self.config['warmup_epochs']:
                base_lr = self.config.get('lr', 2e-5)
                warmup_lr = base_lr * (epoch + 1) / self.config['warmup_epochs']
                for pg in self.optimizer.param_groups:
                    pg['lr'] = warmup_lr

            train_loss, train_components = self._train_epoch(epoch)
            val_loss, val_components = self._validate_epoch(epoch)
            
            if hasattr(self, 'scheduler') and self.scheduler is not None:
                self.scheduler.step(val_loss)

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_loss_components.append(train_components)
            self.val_loss_components.append(val_components)

            epoch_time = time.time() - epoch_start_time
            self.epoch_times.append(epoch_time)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.best_val_loss = best_val_loss
                self._save_checkpoint(epoch, train_loss, val_loss, is_best=True)
            self._log_metrics(epoch, train_loss, val_loss, train_components, val_components)
            self.early_stopper.step(val_loss)
            if self.early_stopper.should_stop:
                self.logger.info(f"Early stopping at epoch {epoch+1} | Best Val Loss: {best_val_loss:.6f}")
                break

        total_time = time.time() - self.start_time
        self.logger.info(f"Fine-tuning completed in {total_time:.2f} seconds")
        self.logger.info(f"Best validation loss: {best_val_loss:.6f}")
        return {"best_val_loss": best_val_loss}

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        epoch_samples = 0
        loss_components = self._setup_loss_trackers()
        grad_accum_steps = self.config.get('grad_accum_steps', 1)
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}", leave=False)
        
        for i, batch in enumerate(progress_bar):
            try:
                x, y, iccd, position = self._process_batch(batch)
                
                with torch.amp.autocast(device_type=str(self.device), enabled=self.config.get('use_amp', False)):
                    reconstructed, mu, log_var = self.model(x, iccd, position)
                
                    if hasattr(self.model, 'loss_function'):
                        loss = self.model.loss_function(reconstructed, y, mu, log_var, epoch)
                    else:
                        loss = self._compute_loss(reconstructed, y, mu, log_var, epoch)
            

                if isinstance(loss, dict):
                    total_loss_value = loss['total'] / grad_accum_steps
                else:
                    total_loss_value = loss / grad_accum_steps
                
                self.scaler.scale(total_loss_value).backward()
                
                if (i + 1) % grad_accum_steps == 0 or (i + 1) == len(self.train_loader):
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                                 max_norm=self.config.get('max_grad_norm', 1.0))
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                
                batch_size = x.size(0)
                if isinstance(loss, dict):
                    current_loss = loss['total'].item() if torch.is_tensor(loss['total']) else loss['total']
                    for key in loss_components:
                        if key in loss:
                            loss_value = loss[key].item() if torch.is_tensor(loss[key]) else loss[key]
                            loss_components[key] += loss_value * batch_size
                else:
                    current_loss = loss.item() if torch.is_tensor(loss) else loss
                
                total_loss += current_loss * batch_size
                epoch_samples += batch_size
                
                progress_bar.set_postfix(loss=current_loss * grad_accum_steps)
                
            except Exception as e:
                self.logger.error(f"Error in training batch {i}: {str(e)}")
                print_full_traceback()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

        avg_train_loss = total_loss / max(epoch_samples, 1)
        for key in loss_components:
            loss_components[key] /= max(epoch_samples, 1)
            
        return avg_train_loss, loss_components

    def _validate_epoch(self, epoch):
        self.model.eval()
        total_loss = 0
        val_samples = 0
        loss_components = self._setup_loss_trackers()
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.val_loader):
                try:
                    x, y, iccd, position = self._process_batch(batch)
                    
                    with torch.amp.autocast(device_type=str(self.device), enabled=self.config.get('use_amp', False)):
                        reconstructed, mu, log_var = self.model(x, iccd, position)
                        if hasattr(self.model, 'loss_function'):
                            loss = self.model.loss_function(reconstructed, y, mu, log_var, epoch)
                        else:
                            loss = self._compute_loss(reconstructed, y, mu, log_var, epoch)

                    batch_size = x.size(0)
                    if isinstance(loss, dict):
                        loss_total = loss['total'].item() if torch.is_tensor(loss['total']) else loss['total']
                        for key in loss_components:
                            if key in loss:
                                loss_value = loss[key].item() if torch.is_tensor(loss[key]) else loss[key]
                                loss_components[key] += loss_value * batch_size
                    else:
                        loss_total = loss.item() if torch.is_tensor(loss) else loss
                    
                    total_loss += loss_total * batch_size
                    val_samples += batch_size

                except Exception as e:
                    self.logger.error(f"Validation error in batch {batch_idx}: {str(e)}")
                    continue
        
        avg_val_loss = total_loss / max(val_samples, 1)
        for key in loss_components:
            loss_components[key] /= max(val_samples, 1)
        return avg_val_loss, loss_components

    def _compute_loss(self, preds, targets, mu=None, log_var=None, epoch=None):
        recon_loss = F.mse_loss(preds, targets)
        kld_loss = 0
        if mu is not None and log_var is not None:
            log_var = torch.clamp(log_var, min=-10, max=10)
            kld_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())
    
        total_loss = (recon_loss +self.loss_weights["kld"] * kld_loss)
        return {
            'total': total_loss,
            'recon': recon_loss,
            'kld': kld_loss
        }

    def _log_metrics(self, epoch, train_loss, val_loss, train_components=None, val_components=None):
        current_lr = self.optimizer.param_groups[0]['lr']
        self.logger.info(
            f"Epoch [{epoch+1}/{self.config.get('epochs', 20)}], "
            f"Train Loss: {train_loss:.6f}, "
            f"Val Loss: {val_loss:.6f}, "
            f"LR: {current_lr:.2e}, "
            f"EarlyStop: {self.early_stopper.counter}/{self.early_stopper.patience}"
        )

    def _save_checkpoint(self, epoch, train_loss, val_loss, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'fisher_matrix': self.fisher_matrix,
            'original_params': self.original_params,
            'config': self.config
        }
        
        if hasattr(self, 'scheduler') and self.scheduler is not None:
            checkpoint['scheduler_state'] = self.scheduler.state_dict()
  
        if is_best:
            torch.save(checkpoint, self.safe_checkpoint_path)
            self.logger.info(f"Saved best model at epoch {epoch+1} with val_loss: {val_loss:.6f}")

        if (epoch + 1) % self.config.get('checkpoint_interval', 10) == 0:
            save_path = os.path.join(self.save_dir, f"finetune_epoch{epoch+1}.pth")
            torch.save(checkpoint, save_path)
            self.logger.info(f"Checkpoint saved at epoch {epoch+1}")


def load_pretrained_checkpoint(checkpoint_path, logger):
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        logger.info(f"Loaded checkpoint from: {checkpoint_path}")
        logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
        logger.info(f"Checkpoint val_loss: {checkpoint.get('val_loss', 'unknown')}")
        return checkpoint
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {str(e)}")
        raise


if __name__ == "__main__":
    args = parse_args('finetune')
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
    
    finetune_dataset = Finetune_StarPSFDataset(cfg.finetune.data_path, 
                                               cfg.finetune.psfex_psf_path, 
                                               cfg.iccd_lst, cfg.device)
    os.makedirs(os.path.join(cfg.finetune.save_path), exist_ok=True)
    
    splitter = DataSplitter(finetune_dataset, cfg.finetune.save_path)
    train_loader, val_loader = splitter.create_train_val_loaders(batch_size=16,val_ratio=0.1,max_batches=30)
    
    finetune_config = {
        'save_dir': cfg.finetune.save_path,  
        'epochs': cfg.finetune.epochs, 
        'lr': cfg.finetune.lr,  
        'weight_decay': cfg.finetune.weight_decay,
        'min_lr': cfg.finetune.min_lr,
        'warmup_epochs': cfg.finetune.warmup_epochs,
        'early_stop_patience': cfg.finetune.early_stop_patience,
        'early_stop_threshold': cfg.finetune.early_stop_threshold,
        'checkpoint_interval': cfg.finetune.checkpoint_interval,
        'use_amp': cfg.use_amp,
        'grad_accum_steps': cfg.finetune.grad_accum_steps,
        'max_grad_norm': cfg.finetune.max_grad_norm,
        'scheduler_patience': cfg.finetune.scheduler_patience,
        'freeze_layers': cfg.finetune.freeze_layers,
        'loss_weights': cfg.finetune.loss_weights
    }
    
    model = ImagePT_iccd_ImagePOS().to(cfg.device)
    
    pretrained_checkpoint_path = os.path.join(cfg.finetune.pretrained_model_dir, 'last_safe_model.pth')
    checkpoint = load_pretrained_checkpoint(pretrained_checkpoint_path, logger)
    
    finetuner = DefocusFinetuner(
        model=model,
        train_loader=train_loader, 
        val_loader=val_loader,
        config=finetune_config,
        device=cfg.device,
        logger=logger,
        checkpoint=checkpoint
    )
    
    logger.info("Starting fine-tuning...")
    result = finetuner.train()
    logger.info(f"Fine-tuning completed. Best validation loss: {result['best_val_loss']:.6f}")