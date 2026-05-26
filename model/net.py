import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

from model.CNN_net.cnn_exrt import CNN_hsi, CNN_msi
from model.HSI.band_embed import BandEmbed
from model.Mamba.CAB import CAB
from model.Mamba.SpaMambaIR import MambaIR as SpaIR
from model.Mamba.SpeMambaIR import MambaIR as SpeIR
from model.MSI.patch_embed import PatchEmbed


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=stride, padding=1, bias=True)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out + x


class Net(nn.Module):
    """CNN + Mamba HSI-MSI fusion network without Transformer branches."""

    def __init__(self, args):
        super().__init__()
        self.args = args

        self.shallow_hsi = nn.Conv2d(args.hsi_channel, args.n_feats, 3, 1, 1)
        self.shallow_msi = nn.Conv2d(args.msi_channel, args.n_feats, 3, 1, 1)
        self.inter_conv = nn.Conv2d(args.n_feats * 2, args.n_feats, 3, 1, 1)

        self.pool_down = nn.MaxPool2d(args.ratio)
        self.up_feat = nn.Sequential(
            nn.Conv2d(args.n_feats, args.ratio * args.ratio * args.n_feats, 3, 1, 1),
            nn.PixelShuffle(args.ratio),
        )

        self.hsi_res_blocks = nn.ModuleList(
            [ResBlock(args.n_feats, args.n_feats) for _ in range(args.hsi_res_blocks)]
        )
        self.msi_res_blocks = nn.ModuleList(
            [ResBlock(args.n_feats, args.n_feats) for _ in range(args.msi_res_blocks)]
        )
        self.hsi_tail = conv3x3(args.n_feats, args.hsi_channel)
        self.msi_tail = conv3x3(args.n_feats, args.hsi_channel)

        self.band_embedding_mamba = BandEmbed(args.hsi_channel, args.hsi_embed_dim)
        self.spectral_mamba = SpeIR(
            img_size=args.img_H // args.ratio,
            in_chans=args.hsi_embed_dim,
            depths=args.depth,
        )
        self.spectral_mamba_norm = nn.LayerNorm(args.hsi_embed_dim)
        self.band_unembed_mamba = nn.Conv2d(args.hsi_embed_dim, args.hsi_channel, 1, 1)
        self.spectral_mamba_out = nn.Conv2d(args.hsi_channel, args.hsi_channel, 3, 1, 1)

        self.band_embedding_cnn = BandEmbed(args.hsi_channel, args.hsi_embed_dim * 2)
        self.spectral_cnn = CNN_hsi(
            in_channels=args.hsi_embed_dim * 2,
            out_channels=args.hsi_embed_dim * 2,
        )
        self.spectral_cnn_norm = nn.LayerNorm(args.hsi_embed_dim * 2)
        self.band_unembed_cnn = nn.Conv2d(args.hsi_embed_dim * 2, args.hsi_channel, 1, 1)
        self.spectral_cnn_attention = CAB(args.hsi_channel)
        self.spectral_cnn_out = nn.Conv2d(args.hsi_channel, args.hsi_channel, 3, 1, 1)

        self.patch_embedding_mamba = PatchEmbed(
            args.hsi_channel,
            args.msi_embed_dim,
            args.patch_size,
        )
        self.spatial_mamba = SpaIR(
            in_chans=args.msi_embed_dim,
            img_size=args.img_H // args.patch_size,
            depths=args.depth,
        )
        self.spatial_mamba_norm = nn.LayerNorm(args.msi_embed_dim)
        self.patch_unembed_mamba = nn.ConvTranspose2d(
            args.msi_embed_dim,
            args.hsi_channel,
            kernel_size=args.patch_size,
            stride=args.patch_size,
        )
        self.spatial_mamba_out = nn.Conv2d(args.hsi_channel, args.hsi_channel, 3, 1, 1, bias=False)

        self.patch_embedding_cnn = PatchEmbed(
            args.hsi_channel,
            args.msi_embed_dim,
            args.patch_size * 2,
        )
        self.spatial_cnn = CNN_msi(
            in_chanels=args.msi_embed_dim,
            out_channels=args.msi_embed_dim,
        )
        self.spatial_cnn_norm = nn.LayerNorm(args.msi_embed_dim)
        self.patch_unembed_cnn = nn.ConvTranspose2d(
            args.msi_embed_dim,
            args.hsi_channel,
            kernel_size=args.patch_size * 2,
            stride=args.patch_size * 2,
        )
        self.spatial_cnn_attention = CAB(args.hsi_channel)
        self.spatial_cnn_out = nn.Conv2d(args.hsi_channel, args.hsi_channel, 3, 1, 1, bias=False)

        self.upsample_hsi = nn.Sequential(
            nn.Conv2d(args.hsi_channel, args.n_feats, 3, 1, 1),
            nn.LeakyReLU(),
            nn.Conv2d(args.n_feats, args.ratio * args.ratio * args.n_feats, 3, 1, 1),
            nn.PixelShuffle(args.ratio),
            nn.Conv2d(args.n_feats, args.hsi_channel, 3, 1, 1),
        )

        self.reconstruction = nn.Sequential(
            nn.Conv2d(args.hsi_channel * 2, args.hsi_channel, 3, 1, 1),
            nn.LeakyReLU(),
            nn.Conv2d(args.hsi_channel, args.hsi_channel, 3, 1, 1),
        )

        self.hsi_mamba_weight = nn.Parameter(torch.ones(1))
        self.hsi_cnn_weight = nn.Parameter(torch.ones(1))
        self.msi_mamba_weight = nn.Parameter(torch.ones(1))
        self.msi_cnn_weight = nn.Parameter(torch.ones(1))

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def _run_res_blocks(self, x, blocks):
        residual = x
        for block in blocks:
            residual = block(residual)
        return x + residual

    def forward(self, lrhsi, hrmsi):
        # lrhsi: [B, hsi_channel, h, w]
        # hrmsi: [B, msi_channel, H, W]
        hsi_feat = self.shallow_hsi(lrhsi)
        msi_feat = self.shallow_msi(hrmsi)

        hsi_feat_up = self.up_feat(hsi_feat)
        msi_feat_down = self.pool_down(msi_feat)

        hsi_feat = torch.cat((hsi_feat, msi_feat_down), dim=1)
        msi_feat = torch.cat((msi_feat, hsi_feat_up), dim=1)
        hsi_feat = self.inter_conv(hsi_feat)
        msi_feat = self.inter_conv(msi_feat)

        hsi_feat = self._run_res_blocks(hsi_feat, self.hsi_res_blocks)
        hsi_feat = self.hsi_tail(hsi_feat)

        msi_feat = self._run_res_blocks(msi_feat, self.msi_res_blocks)
        msi_feat = self.msi_tail(msi_feat)

        spectral_mamba = self.band_embedding_mamba(hsi_feat)
        spectral_mamba = self.spectral_mamba(spectral_mamba)
        spectral_mamba = self.spectral_mamba_norm(
            spectral_mamba.permute(0, 2, 3, 1)
        ).permute(0, 3, 1, 2)
        spectral_mamba = self.band_unembed_mamba(spectral_mamba)
        spectral_mamba = self.spectral_mamba_out(spectral_mamba)

        spectral_cnn = self.band_embedding_cnn(hsi_feat)
        spectral_cnn = self.spectral_cnn(spectral_cnn)
        spectral_cnn = self.spectral_cnn_norm(
            spectral_cnn.permute(0, 2, 3, 1)
        ).permute(0, 3, 1, 2)
        spectral_cnn = self.band_unembed_cnn(spectral_cnn)
        spectral_cnn = self.spectral_cnn_attention(spectral_cnn)
        spectral_cnn = self.spectral_cnn_out(spectral_cnn)

        hsi_weight_sum = self.hsi_mamba_weight + self.hsi_cnn_weight
        hsi_detail = (
            spectral_mamba * (self.hsi_mamba_weight / hsi_weight_sum)
            + spectral_cnn * (self.hsi_cnn_weight / hsi_weight_sum)
        )

        hsi_hr = self.upsample_hsi(hsi_feat + hsi_detail)

        spatial_mamba = self.patch_embedding_mamba(msi_feat)
        spatial_mamba = self.spatial_mamba(spatial_mamba)
        spatial_mamba = self.spatial_mamba_norm(
            spatial_mamba.permute(0, 2, 3, 1)
        ).permute(0, 3, 1, 2)
        spatial_mamba = self.patch_unembed_mamba(spatial_mamba)
        spatial_mamba = self.spatial_mamba_out(spatial_mamba)

        spatial_cnn = self.patch_embedding_cnn(msi_feat)
        spatial_cnn = self.spatial_cnn(spatial_cnn)
        spatial_cnn = self.spatial_cnn_norm(
            spatial_cnn.permute(0, 2, 3, 1)
        ).permute(0, 3, 1, 2)
        spatial_cnn = self.patch_unembed_cnn(spatial_cnn)
        spatial_cnn = self.spatial_cnn_attention(spatial_cnn)
        spatial_cnn = self.spatial_cnn_out(spatial_cnn)

        msi_weight_sum = self.msi_mamba_weight + self.msi_cnn_weight
        msi_detail = (
            spatial_mamba * (self.msi_mamba_weight / msi_weight_sum)
            + spatial_cnn * (self.msi_cnn_weight / msi_weight_sum)
        )
        msi_hr = msi_feat + msi_detail

        fused = torch.cat((hsi_hr, msi_hr), dim=1)
        return self.reconstruction(fused)
