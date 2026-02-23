import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn import (
    TransformerEncoder,
    TransformerDecoder,
    TransformerEncoderLayer,
    TransformerDecoderLayer,
)

class ImagePT_iccd_ImagePOS(nn.Module):
    def __init__(
        self,
        input_size=(32, 32),
        d_model=512,
        nhead=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=1024,
        dropout=0.1,
        latent_dim=256,
        num_ccds=30,
        device = 'cuda'
    ):
        super().__init__()
        self.device = device
        self.input_size = input_size
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(ResBlock(1, 32, stride=2),
                                     ResBlock(32, 64, stride=2),
                                     ResBlock(64, 128, stride=2),
                                     nn.Conv2d(128, 256, 3, padding=1),
                                     nn.BatchNorm2d(256),
                                     nn.ReLU(),
                                     AttentionBlock(256))

        self.flatten_size = 256 * 4 * 4
        self.proj_to_d_model = nn.Sequential(nn.Linear(256*4*4, 1024),
                                             nn.LayerNorm(1024),
                                             nn.GELU(),
                                             nn.Linear(1024, d_model))

        self.pos_encoder = PositionalEncoding2D()
        self.ccd_encoder = nn.Sequential(nn.Embedding(num_ccds, d_model),
                                         nn.Linear(d_model, d_model),
                                         nn.LayerNorm(d_model),
                                         nn.GELU(),
                                         nn.Linear(d_model, d_model))
        self.ccd_attention = nn.MultiheadAttention(d_model, nhead)
        self.fc_gamma = nn.Linear(d_model, 256)
        self.fc_beta = nn.Linear(d_model, 256)

        encoder_layer = TransformerEncoderLayer(d_model=d_model, 
                                                nhead=nhead,
                                                dim_feedforward=dim_feedforward, 
                                                dropout=dropout,batch_first=True)
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_encoder_layers)

        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_log_var = nn.Linear(d_model, latent_dim)
        self.latent_proj = nn.Sequential(nn.Linear(latent_dim, d_model),
                                         nn.LayerNorm(d_model),
                                         nn.LeakyReLU(0.2))

        self.proj_from_transformer = nn.Linear(d_model, self.flatten_size) 
        decoder_layer = TransformerDecoderLayer(d_model=d_model, 
                                                nhead=nhead,
                                                dim_feedforward=dim_feedforward, 
                                                dropout=dropout, batch_first=True)
        self.transformer_decoder = TransformerDecoder(decoder_layer, num_decoder_layers)

        self._init_weights()
        self.decoder = EnhancedDecoder()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def encode(self, x, ccd_id=None, position=None):
        x = self.encoder(x)
        if position is not None:
            pos_feat = self.pos_encoder(position)  
            x = x + pos_feat 
        x = x.flatten(1)  
        x = self.proj_to_d_model(x) 
        if ccd_id is not None:
            ccd_feat = self.ccd_encoder(ccd_id)  
            x = x + ccd_feat  
        encoded = self.transformer_encoder(x)  
        mu = self.fc_mu(encoded)
        log_var = self.fc_log_var(encoded)  
        return mu, log_var

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, ccd_id=None, position=None):
        z = self.latent_proj(z.squeeze(0))  
        if ccd_id is not None:
            ccd_feat = self.ccd_encoder(ccd_id)  
            z = z + ccd_feat          
        z = z.unsqueeze(0)  
        decoded = self.transformer_decoder(z, z)  
        decoded = decoded.squeeze(0)  
        x = self.proj_from_transformer(decoded)  
        x = x.view(-1, 256, 4, 4)
        if ccd_id is not None:
            ccd_embed = self.ccd_encoder(ccd_id)  
            gamma = self.fc_gamma(ccd_embed).view(-1, 256, 1, 1)
            beta = self.fc_beta(ccd_embed).view(-1, 256, 1, 1)
            x = x * (1 + gamma) + beta
        if position is not None:
            pos_feat = self.pos_encoder(position)  
            x = x + pos_feat
        return self.decoder(x)  

    def forward(self, x, ccd_id=None, position=None):
        mu, log_var = self.encode(x, ccd_id, position)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z, ccd_id, position)
        return recon.squeeze(1), mu, log_var
            
    def loss_function(self, reconstructed, y, mu, log_var, epoch):
        if y.shape != reconstructed.shape:
            y = y.squeeze(1) 
        losses = {}
        losses['recon'] = F.mse_loss(reconstructed, y, reduction='sum')
        
        ramp = min(epoch / 20, 1.0)
        kl_weight = 0.01 + (1.0 - 0.01) * ramp
        log_var = torch.clamp(log_var, min=-10, max=10)  
        losses['kld'] = (-0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())) * kl_weight
        losses['total'] = losses['recon'] + losses['kld']
        
        return {'total': losses['total'], 'recon': losses['recon'], 'kld': losses['kld'] }        

class PositionalEncoding2D(nn.Module):
    def __init__(self, in_channels=2, out_channels=256, height=4, width=4):
        super().__init__()
        self.height = height
        self.width = width
        self.out_channels = out_channels
        
        self.coord_net = nn.Sequential(nn.Linear(in_channels, 128),
                                       nn.ReLU(),
                                       nn.Linear(128, out_channels),
                                       nn.ReLU())
        y_grid, x_grid = torch.meshgrid(torch.linspace(-1, 1, height),
                                        torch.linspace(-1, 1, width),
                                        indexing='ij')
        self.register_buffer('grid', torch.stack([x_grid, y_grid], dim=-1)) 

    def forward(self, xy_norm: torch.Tensor):
        B = xy_norm.shape[0]
        center_xy = xy_norm * 2 - 1  
        offset = self.grid.unsqueeze(0) - center_xy.reshape(B, 1, 1, 2) 
        pos_feat = self.coord_net(offset.reshape(-1, 2))  
        pos_feat = pos_feat.reshape(B, self.height, self.width, self.out_channels)
        return pos_feat.permute(0, 3, 1, 2)

class EnhancedDecoder(nn.Module):
    def __init__(self, in_channels=256, out_channels=1):
        super().__init__()
        self.init_conv = nn.Sequential(nn.Conv2d(in_channels, 128, 3, padding=1),
                                       nn.BatchNorm2d(128),
                                       nn.LeakyReLU(0.2))
        self.up1 = self._make_up_block(128, 128) 
        self.up2 = self._make_up_block(128, 64)   
        self.up3 = self._make_up_block(64, 64)    
        self.up4 = self._make_up_block(64, 32)    
        self.attn = AttentionBlock(32)
        self.final = nn.Sequential(nn.Conv2d(32, 16, 3, padding=1),
                                   nn.LeakyReLU(0.2),
                                   nn.Conv2d(16, out_channels, 1),
                                   nn.Sigmoid())
    
    def _make_up_block(self, in_ch, out_ch):
        return nn.Sequential(nn.Conv2d(in_ch, out_ch*4, 3, padding=1),
                             nn.PixelShuffle(2), 
                             nn.BatchNorm2d(out_ch),
                             nn.LeakyReLU(0.2))
    
    def forward(self, x):
        x = self.init_conv(x) 
        x = self.up1(x)        
        x = self.up2(x)        
        x = self.up3(x)        
        x = self.up4(x)      
        x = self.attn(x)      
        return self.final(x)   

class AttentionBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.channel_att = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                         nn.Conv2d(in_ch, in_ch // 8, 1),
                                         nn.ReLU(),
                                         nn.Conv2d(in_ch // 8, in_ch, 1),
                                         nn.Sigmoid())
        self.spatial_att = nn.Sequential(nn.Conv2d(in_ch, 1, 1),
                                         nn.Sigmoid())

    def forward(self, x):
        ca = self.channel_att(x)
        sa = self.spatial_att(x)
        return x * ca * sa + x

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, upsample=False):
        super().__init__()
        self.upsample = upsample
        conv_layers = []
        if upsample:
            conv_layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
            conv_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
        else:
            conv_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1))
        
        conv_layers.extend([nn.BatchNorm2d(out_ch),
                            nn.LeakyReLU(0.2),
                            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                            nn.BatchNorm2d(out_ch)])
        self.conv = nn.Sequential(*conv_layers)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            if upsample:
                self.shortcut = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                                              nn.Conv2d(in_ch, out_ch, kernel_size=1),
                                              nn.BatchNorm2d(out_ch))
            else:
                self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride),
                                              nn.BatchNorm2d(out_ch))

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.conv(x)
        if x.shape != identity.shape:
            h, w = identity.shape[2:]
            x = F.interpolate(x, size=(h,w), mode='nearest')
        return F.leaky_relu(x + identity, 0.2)
    