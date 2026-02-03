import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 说明
# =====================================================================
# 本项目当前主路径：
# - conditioning: concat（在 ddm.py 中强制）
# - no attention / no PDE / no multi-scale fusion
#
# 之前的 cross-attn / cond-adapter / PDE / 多尺度融合属于实验性冗余分支，
# 在当前配置下不会启用，且容易造成“到底有没有用上条件/模块”的困惑。
# 因此这里精简为一个标准的（无 attention）UNet，仅保留必要组件。


def get_timestep_embedding(timesteps, embedding_dim):
    """标准 LDM/SD sinusoidal timestep embedding."""
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


def nonlinearity(x):
    return x * torch.sigmoid(x)


class AdaptiveGroupNorm(nn.Module):
    """GroupNorm wrapper matching SD style (affine=False)."""

    def __init__(self, num_channels, eps=1e-6, affine=False):
        super().__init__()
        if num_channels <= 4:
            num_groups = 1
        else:
            num_groups = 32
            while num_groups > 1 and num_channels % num_groups != 0:
                num_groups //= 2
            if num_groups > 1 and num_channels // num_groups < 2:
                num_groups = max(1, num_channels // 4)

        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=eps, affine=affine)

    def forward(self, x):
        return self.norm(x)


def Normalize(in_channels):
    return AdaptiveGroupNorm(in_channels, eps=1e-6, affine=False)


class Upsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        self.conv = nn.Conv2d(in_channels, in_channels, 3, 1, 1) if with_conv else None

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.conv is not None:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, with_conv):
        super().__init__()
        self.with_conv = with_conv
        self.conv = nn.Conv2d(in_channels, in_channels, 3, 2, 1) if with_conv else None

    def forward(self, x):
        if self.conv is not None:
            return self.conv(x)
        return F.avg_pool2d(x, kernel_size=2, stride=2)


class ResnetBlock(nn.Module):
    """标准 LDM/SD ResNet block（无 attention）。"""

    def __init__(
        self,
        *,
        in_channels,
        out_channels=None,
        conv_shortcut=False,
        dropout,
        temb_channels,
    ):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm1 = Normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)

        self.temb_proj = nn.Linear(temb_channels, out_channels)
        self.temb_scale = nn.Parameter(torch.zeros(1))

        self.norm2 = Normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)

        if in_channels != out_channels:
            if conv_shortcut:
                self.shortcut = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
            else:
                self.shortcut = nn.Conv2d(in_channels, out_channels, 1, 1, 0)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, temb):
        h = self.norm1(x)
        h = nonlinearity(h)
        h = self.conv1(h)

        if temb is not None:
            temb_out = self.temb_proj(nonlinearity(temb))
            h = h + self.temb_scale * temb_out[:, :, None, None]

        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return self.shortcut(x) + h


class StableDiffusionUNet(nn.Module):
    """精简版 UNet：仅支持 concat-conditioning 训练/采样的主路径。"""

    def __init__(self, config):
        super().__init__()
        self.config = config

        ch = config.model.ch
        out_ch = config.model.out_ch
        ch_mult = tuple(config.model.ch_mult)
        num_res_blocks = int(config.model.num_res_blocks)
        dropout = float(config.model.dropout)
        resamp_with_conv = bool(config.model.resamp_with_conv)
        in_channels = int(config.model.in_channels)

        self.ch = ch
        self.temb_ch = ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks

        # timestep embedding
        self.temb = nn.ModuleList(
            [
                nn.Linear(ch, self.temb_ch),
                nn.Linear(self.temb_ch, self.temb_ch),
            ]
        )

        # in
        self.conv_in = nn.Conv2d(in_channels, ch, 3, 1, 1)

        # down
        self.down = nn.ModuleList()
        hs_channels = [ch]
        block_in = ch
        down_channels = [ch * m for m in ch_mult]

        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            block_out = down_channels[i_level]
            for _ in range(num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        conv_shortcut=resamp_with_conv,
                    )
                )
                block_in = block_out
                hs_channels.append(block_in)

            down_module = nn.Module()
            down_module.block = block
            if i_level != self.num_resolutions - 1:
                down_module.downsample = Downsample(block_in, resamp_with_conv)
                hs_channels.append(block_in)
            else:
                down_module.downsample = None
            self.down.append(down_module)

        # mid
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=self.temb_ch, dropout=dropout)
        self.mid.block_2 = ResnetBlock(in_channels=block_in, out_channels=block_in, temb_channels=self.temb_ch, dropout=dropout)

        # up
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            block_out = down_channels[i_level]
            for _ in range(num_res_blocks + 1):
                skip_ch = hs_channels.pop()
                block.append(
                    ResnetBlock(
                        in_channels=block_in + skip_ch,
                        out_channels=block_out,
                        temb_channels=self.temb_ch,
                        dropout=dropout,
                        conv_shortcut=resamp_with_conv,
                    )
                )
                block_in = block_out

            up_module = nn.Module()
            up_module.block = block
            up_module.upsample = Upsample(block_in, resamp_with_conv) if i_level != 0 else None
            self.up.insert(0, up_module)

        assert len(hs_channels) == 0, f"Skip connection mismatch: {len(hs_channels)} remaining"

        # out
        self.conv_out = nn.Conv2d(block_in, out_ch, 3, 1, 1)
        nn.init.normal_(self.conv_out.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t, z_cond=None):
        # z_cond 在 concat-conditioning 下不使用（条件已在输入处拼接）
        if t.dtype != torch.float32:
            t = t.float()

        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb[1](temb)

        hs = []
        h = self.conv_in(x)
        hs.append(h)

        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h, temb)
                hs.append(h)
            if self.down[i_level].downsample is not None:
                h = self.down[i_level].downsample(h)
                hs.append(h)

        h = self.mid.block_1(h, temb)
        h = self.mid.block_2(h, temb)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                skip = hs.pop()
                if h.shape[2:] != skip.shape[2:]:
                    h = F.interpolate(h, size=skip.shape[2:], mode="nearest")
                h = torch.cat([h, skip], dim=1)
                h = self.up[i_level].block[i_block](h, temb)
            if self.up[i_level].upsample is not None:
                h = self.up[i_level].upsample(h)

        return self.conv_out(h)


class DiffusionUNet(nn.Module):
    """兼容原有接口的包装器"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = StableDiffusionUNet(config)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"DiffusionUNet initialized. Total params: {total_params:,}")

    def forward(self, x, t, z_cond=None):
        return self.model(x, t, z_cond=z_cond)
