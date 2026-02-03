import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(num_groups=min(32, out_ch), num_channels=out_ch),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = ConvBlock(in_ch, out_ch)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x):
        h = self.block(x)
        return h, self.down(h)


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.block = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class RefinerUNet(nn.Module):
    """
    Stage-2 pixel-domain refiner (no attention).

    输入：
    - x_cond:  [B, 3, H, W] 条件图（degraded/输入）
    - x_stage1:[B, 3, H, W] Stage-1（latent diffusion）输出
    输出：
    - x_refined:[B, 3, H, W] 细化后的结果

    设计：预测 residual，然后 x_refined = clamp(x_stage1 + residual, 0, 1)
    这样更稳定，也更符合“stage1 定结构、stage2 补纹理”的目标。
    """

    def __init__(
        self,
        in_channels: int = 6,
        base_channels: int = 64,
        use_wavelet_hf: bool = False,
        hf_scale: float = 1.0,
        use_wavelet_branch: bool = True,
    ):
        super().__init__()
        self.use_wavelet_hf = bool(use_wavelet_hf)
        self.hf_scale = float(hf_scale)
        self.use_wavelet_branch = bool(use_wavelet_branch)
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.in_conv = ConvBlock(in_channels, c1)
        self.down1 = Down(c1, c2)
        self.down2 = Down(c2, c3)
        self.down3 = Down(c3, c4)

        self.mid = ConvBlock(c4, c4)

        self.up3 = Up(c4, c4, c3)
        self.up2 = Up(c3, c3, c2)
        self.up1 = Up(c2, c2, c1)

        # spatial head (Δx)
        self.out_spatial = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.out_spatial.weight)
        nn.init.zeros_(self.out_spatial.bias)

        # fusion gate (g in [0,1]) to blend spatial vs wavelet reconstruction
        self.out_gate = nn.Conv2d(c1, 1, 3, padding=1)
        nn.init.zeros_(self.out_gate.weight)
        nn.init.zeros_(self.out_gate.bias)

        # wavelet head (ΔLH, ΔHL, ΔHH) at ~H/2 resolution
        # attach to s2 (feature map before down2's stride-2) which is at half resolution when input is even.
        self.out_wavelet = nn.Conv2d(c3, 9, 3, padding=1) if self.use_wavelet_branch else None
        if self.out_wavelet is not None:
            nn.init.zeros_(self.out_wavelet.weight)
            nn.init.zeros_(self.out_wavelet.bias)

    def forward(self, x_cond, x_stage1):
        # =====================================================
        # Forward HF conditioning (方案一：从前往后传递小波高频)
        # - 默认输入：cat([x_cond, x_stage1]) => 6ch
        # - 若启用：cat([x_cond, HF(x_cond), x_stage1]) => 9ch
        # =====================================================
        # 确保 x_stage1 与 x_cond 的空间尺寸一致（VAE decode 可能改变尺寸）
        if x_stage1.shape[2:] != x_cond.shape[2:]:
            x_stage1 = F.interpolate(x_stage1, size=x_cond.shape[2:], mode='bilinear', align_corners=False)
        
        if self.use_wavelet_hf:
            from utils.sampling import wavelet_high_freq_map
            x_hf = wavelet_high_freq_map(x_cond, scale=self.hf_scale)
            # 确保 x_hf 与 x_cond 的空间尺寸一致（通常应该一致，但为了安全起见）
            if x_hf.shape[2:] != x_cond.shape[2:]:
                x_hf = F.interpolate(x_hf, size=x_cond.shape[2:], mode='bilinear', align_corners=False)
            x_in = torch.cat([x_cond, x_hf, x_stage1], dim=1)
        else:
            x_in = torch.cat([x_cond, x_stage1], dim=1)

        h0 = self.in_conv(x_in)
        s1, h1 = self.down1(h0)
        s2, h2 = self.down2(h1)  # s2 is ~H/2 feature map
        s3, h3 = self.down3(h2)

        h = self.mid(h3)

        h = self.up3(h, s3)
        h = self.up2(h, s2)
        h = self.up1(h, s1)

        # -----------------------------------------------------
        # spatial refinement
        # -----------------------------------------------------
        delta_x = self.out_spatial(h)
        x_spa = x_stage1 + delta_x

        # -----------------------------------------------------
        # wavelet refinement (optional)
        # -----------------------------------------------------
        x_wave = None
        if self.out_wavelet is not None:
            from utils.sampling import haar_dwt2, haar_idwt2

            ll1, lh1, hl1, hh1, _, out_hw = haar_dwt2(x_stage1)
            # predict delta subbands at feature resolution, then resize to match subband size
            d = self.out_wavelet(s2)  # [B,9,h2,w2] expected ~ [B,9,H/2,W/2]
            if d.shape[-2:] != lh1.shape[-2:]:
                d = F.interpolate(d, size=lh1.shape[-2:], mode="nearest")
            d_lh, d_hl, d_hh = torch.chunk(d, chunks=3, dim=1)  # each [B,3,h,w]

            lh2 = lh1 + d_lh
            hl2 = hl1 + d_hl
            hh2 = hh1 + d_hh
            x_wave = haar_idwt2(ll1, lh2, hl2, hh2, out_hw=out_hw)

        # -----------------------------------------------------
        # fuse
        # -----------------------------------------------------
        if x_wave is None:
            x_out = x_spa
        else:
            g = torch.sigmoid(self.out_gate(h))  # [B,1,H,W]
            x_out = (1.0 - g) * x_spa + g * x_wave

        x_out = x_out.clamp(0.0, 1.0)
        return x_out

