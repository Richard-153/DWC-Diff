import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import utils.sampling
import copy

from models.unet import DiffusionUNet
from models.vae import SDOfficialVAE
from models.refiner_unet import RefinerUNet
from utils.model_utils import maybe_data_parallel, unwrap_model, strip_module_prefix, should_use_data_parallel


# ============================================================
# Beta schedule
# ============================================================

def get_beta_schedule(schedule, beta_start, beta_end, T):
    if schedule == "linear":
        return np.linspace(beta_start, beta_end, T, dtype=np.float64)
    elif schedule == "cosine":
        steps = T + 1
        x = np.linspace(0, T, steps)
        alphas_cumprod = np.cos((x / T + 0.008) / 1.008 * np.pi / 2) ** 2
        alphas_cumprod /= alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 1e-4, 0.999)
    else:
        raise NotImplementedError(f"Unknown beta schedule: {schedule}")


"""
损失函数说明：
- 当前训练目标只保留 diffusion 的 v/eps 回归 MSE（见 noise_estimation_loss）。
- 之前实验性的 latent 辅助损失（Var/Energy/HF/Grad/PDE 等）已移除，以避免无效分支干扰与配置歧义。
"""


def noise_estimation_loss(
    model,
    z0,
    z_cond,
    z_cond_hf,
    t,
    noise,
    betas,
    alpha_bar,
    prediction_type='eps',
    conditioning_mode="crossattn",
    return_z0_pred=False,  # 是否返回 z0_pred（用于像素域 refiner/纹理损失）
):
    """
    Conditional latent diffusion loss (supports both epsilon and v-prediction)

    Args:
        model: UNet
        z0: clean target latent
        z_cond: conditional latent
        z_cond_hf: optional HF(z_cond) for concat-conditioning
        t: timestep [B]
        noise: sampled noise
        betas: diffusion betas
        alpha_bar: cumulative product of alphas [T]
        prediction_type: 'eps' for epsilon-prediction, 'v' for v-prediction
    """
    # ------------------------------------------------------------
    # 1. alpha_bar at timestep t
    # ------------------------------------------------------------
    # 标准LDM实现：alpha_bar[t] 直接对应 timestep t
    # t的范围是[0, T-1]，alpha_bar[t]对应timestep t
    alpha_bar_t = alpha_bar.index_select(0, t).view(-1, 1, 1, 1)

    sqrt_alpha_bar_t = alpha_bar_t.sqrt()
    sqrt_one_minus_alpha_bar_t = (1.0 - alpha_bar_t).sqrt()

    # ------------------------------------------------------------
    # 2. forward diffusion
    # ------------------------------------------------------------
    z_t = sqrt_alpha_bar_t * z0 + sqrt_one_minus_alpha_bar_t * noise

    # ------------------------------------------------------------
    # 3. model prediction (conditional)
    # ------------------------------------------------------------
    # conditioning_mode:
    # - crossattn: model(z_t, t, z_cond=z_cond)
    # - concat:    model(cat([z_t, z_cond], 1), t)  (更稳的 restoration 基线)
    mode = str(conditioning_mode).lower()
    if mode in ["crossattn", "cross_attn", "cross_attention"]:
        pred = model(z_t, t, z_cond=z_cond)
    elif mode in ["concat", "cat"]:
        if z_cond_hf is not None:
            pred = model(torch.cat([z_t, z_cond, z_cond_hf], dim=1), t, z_cond=None)
        else:
            pred = model(torch.cat([z_t, z_cond], dim=1), t, z_cond=None)
    elif mode in ["none", "uncond", "unconditional"]:
        pred = model(z_t, t, z_cond=None)
    else:
        raise ValueError(f"Unknown conditioning_mode: {conditioning_mode}")

    # ------------------------------------------------------------
    # 4. compute loss based on prediction type
    # ------------------------------------------------------------
    # ============================================================
    # ✅ 简化：只保留扩散的“噪声回归 MSE”（v/eps 二选一）
    # - 不再计算/维护 latent 的 Var/Energy/HF/Grad/PDE 辅助损失
    # - 仍支持 return_z0_pred（用于 stage-2 refiner 联合训练）
    # ============================================================
    z0_pred = None
    # 从函数属性中读取 L1 损失权重
    latent_l1_weight = getattr(noise_estimation_loss, '_latent_l1_weight', 0.1)  # 默认 0.1
    
    if prediction_type == 'eps':
        # 计算逐样本的 MSE（未平均）
        loss_per_sample_mse = (noise - pred) ** 2
        loss_per_sample_mse = loss_per_sample_mse.view(noise.shape[0], -1).mean(dim=1)  # [B]
        
        # ✅ 添加 L1 损失（对细节更敏感）
        loss_per_sample_l1 = torch.abs(noise - pred)
        loss_per_sample_l1 = loss_per_sample_l1.view(noise.shape[0], -1).mean(dim=1)  # [B]
        
        # 混合 MSE 和 L1
        loss_per_sample = loss_per_sample_mse + latent_l1_weight * loss_per_sample_l1
        
        if return_z0_pred:
            # 从 epsilon 恢复 z0_pred（供 refiner decode 使用）
            z0_pred = (z_t - sqrt_one_minus_alpha_bar_t * pred) / sqrt_alpha_bar_t.clamp(min=1e-8)
    elif prediction_type == 'v':
        alpha_t = sqrt_alpha_bar_t
        sigma_t = sqrt_one_minus_alpha_bar_t
        v_target = alpha_t * noise - sigma_t * z0
        
        # 计算逐样本的 MSE（未平均）
        loss_per_sample_mse = (v_target - pred) ** 2
        loss_per_sample_mse = loss_per_sample_mse.view(v_target.shape[0], -1).mean(dim=1)  # [B]
        
        # ✅ 添加 L1 损失（对细节更敏感）
        loss_per_sample_l1 = torch.abs(v_target - pred)
        loss_per_sample_l1 = loss_per_sample_l1.view(v_target.shape[0], -1).mean(dim=1)  # [B]
        
        # 混合 MSE 和 L1
        loss_per_sample = loss_per_sample_mse + latent_l1_weight * loss_per_sample_l1
        
        if return_z0_pred:
            # 从 v 恢复 z0_pred（标准 LDM 公式）
            z0_pred = alpha_t * z_t - sigma_t * pred
    else:
        raise ValueError(f"Unknown prediction_type: {prediction_type}")

    # ============================================================
    # ✅ SNR 加权（min-SNR gamma）：提升低噪声 timestep 的权重
    # - 对于 v-prediction，SNR = alpha_bar / (1 - alpha_bar)
    # - 对于 eps-prediction，同样使用 SNR 加权
    # - min-SNR gamma 策略：weight = clamp(SNR / gamma, min=1.0)
    #   当 gamma 较大时，低噪声 timestep（高 SNR）获得更高权重
    # ============================================================
    # 从函数参数中读取配置（如果传入）
    use_snr_weighting = getattr(noise_estimation_loss, '_use_snr_weighting', True)  # 默认启用
    snr_gamma = getattr(noise_estimation_loss, '_snr_gamma', 5.0)  # 默认 gamma=5.0
    
    # 分别计算 MSE 和 L1 用于记录
    if prediction_type == 'eps':
        loss_mse_value = torch.mean((noise - pred) ** 2).item()
        loss_l1_value = torch.mean(torch.abs(noise - pred)).item() if latent_l1_weight > 0 else 0.0
    elif prediction_type == 'v':
        loss_mse_value = torch.mean((v_target - pred) ** 2).item()
        loss_l1_value = torch.mean(torch.abs(v_target - pred)).item() if latent_l1_weight > 0 else 0.0
    
    # 应用 SNR 加权（如果启用）
    if use_snr_weighting:
        # 计算 SNR：SNR = alpha_bar / (1 - alpha_bar)
        snr = alpha_bar_t / (1.0 - alpha_bar_t + 1e-8)  # [B, 1, 1, 1]
        # min-SNR gamma 加权：weight = clamp(SNR / gamma, min=1.0)
        # 当 SNR < gamma 时，权重 = 1.0（不降低高噪声 timestep 的权重）
        # 当 SNR >= gamma 时，权重 = SNR / gamma（提升低噪声 timestep 的权重）
        snr_weight = torch.clamp(snr / snr_gamma, min=1.0).squeeze()  # [B]
        # 对每个样本应用权重
        loss_per_sample = loss_per_sample * snr_weight
        # 重新平均
        loss = loss_per_sample.mean()
    else:
        # 不使用 SNR 加权，直接平均
        loss = loss_per_sample.mean()

    # 数值保护：只要损失是有限值就继续，否则直接置零（避免训练炸掉）
    if torch.isnan(loss) or torch.isinf(loss):
        print("  ⚠️ Warning: diffusion loss is NaN/Inf, replacing with 0.0")
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    loss_dict = {
        'total': float(loss.item()),
        'mse': float(loss_mse_value),
        'l1': float(loss_l1_value),
        'l1_weight': float(latent_l1_weight),
    }

    if return_z0_pred:
        return loss, loss_dict, z0_pred
    return loss, loss_dict





# ============================================================
# Main DDM class (NO training loop)
# ============================================================

class DenoisingDiffusion(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.device
        self.use_dp = should_use_data_parallel(device=self.device)
        
        # 读取use_latent配置
        self.use_latent = getattr(config, 'use_latent', True)

        # ----------------------------------------------------
        # VAE (optional; only used when use_latent=True)
        # ----------------------------------------------------
        if self.use_latent:
            print("=> loading SD official VAE")
            vae_core = SDOfficialVAE(config).to(self.device)
            vae_core.eval()
            self.vae = maybe_data_parallel(vae_core, device=self.device)
            latent_ch = unwrap_model(self.vae).z_channels
        else:
            # 像素域：不加载VAE
            self.vae = None
            latent_ch = int(getattr(config.data, 'channels', 3))

        # ----------------------------------------------------
        # Forward HF conditioning config (方案一)
        # ----------------------------------------------------
        cond_cfg = getattr(config, "conditioning", None)
        self.enable_wavelet_hf = bool(getattr(cond_cfg, "enable_wavelet_hf", False)) if cond_cfg is not None else False
        self.hf_scale = float(getattr(cond_cfg, "hf_scale", 1.0)) if cond_cfg is not None else 1.0
        self.hf_in_diffusion = bool(getattr(cond_cfg, "hf_in_diffusion", True)) if cond_cfg is not None else False
        self.hf_in_refiner = bool(getattr(cond_cfg, "hf_in_refiner", True)) if cond_cfg is not None else False

        # ----------------------------------------------------
        # UNet (latent diffusion)
        # ----------------------------------------------------
        # ✅ 不要在模型内部“反向改写”外部传入的 config：
        # - 外部 config 应该是不可变输入（便于复现/调试）
        # - 模型内部若需要派生字段（in_channels/out_ch/sampling_fn等），使用深拷贝后的配置
        self.model_config = copy.deepcopy(config)
        # =====================================================
        # Conditioning mode
        #
        # 用户需求：
        # - 去掉 LDM 中的 attention（cross-attn）
        # - 条件改成拼接（concat）
        #
        # 因此这里对 conditional restoration 任务强制使用 concat-conditioning，
        # 并显式禁用 cross-attn，避免出现“配置里开了但实际走 cross-attn”的不一致。
        #
        # 注意：这会改变模型输入通道数（*2），因此需要按该模式训练或加载对应 checkpoint。
        # =====================================================
        is_conditional = bool(getattr(config.data, 'conditional', False))
        if not is_conditional:
            self.conditioning_mode = "none"
        else:
            # 强制 concat-conditioning
            self.conditioning_mode = "concat"
            # 强制禁用 cross-attn
            self.model_config.model.use_cross_attention = False

        if is_conditional and self.conditioning_mode in ["none", "uncond", "unconditional"]:
            raise ValueError(
                "config.data.conditional=True but model.conditioning_mode is 'none'. "
                "This will train an unconditional model and usually causes over-smoothing / texture loss."
            )

        # 根据 conditioning_mode 配置 UNet 的输入通道与 cross-attn 开关
        if self.conditioning_mode in ["concat", "cat"]:
            # concat：UNet 只需要标准 ResNetBlock（关闭 cross-attn），输入通道翻倍
            self.model_config.model.use_cross_attention = False
            # 方案一：额外拼接 HF(z_cond)
            if self.enable_wavelet_hf and self.hf_in_diffusion:
                self.model_config.model.in_channels = latent_ch * 3
            else:
                self.model_config.model.in_channels = latent_ch * 2
            self.model_config.model.out_ch = latent_ch
        else:
            # crossattn / none：UNet 输入只接收 z_t
            self.model_config.model.in_channels = latent_ch
            self.model_config.model.out_ch = latent_ch

        print(
            f"=> Using {'latent' if self.use_latent else 'pixel'} diffusion: "
            f"in_channels={self.model_config.model.in_channels}, "
            f"out_channels={self.model_config.model.out_ch}"
        )
        print(f"=> Conditioning mode: {self.conditioning_mode}")

        model_core = DiffusionUNet(self.model_config).to(self.device)
        self.model = maybe_data_parallel(model_core, device=self.device)

        # ----------------------------------------------------
        # Stage-2 Refiner（像素域，联合训练可选）
        # ----------------------------------------------------
        self.refiner = None
        ref_cfg = getattr(config, "refiner", None)
        joint_train = bool(getattr(ref_cfg, "joint_train", False)) if ref_cfg is not None else False
        if joint_train:
            base_ch = int(getattr(ref_cfg, "base_channels", 64)) if ref_cfg is not None else 64
            # 方案一：refiner 额外输入 HF(x_cond) => +3 channels
            use_hf_ref = bool(self.enable_wavelet_hf and self.hf_in_refiner)
            in_ch_ref = 9 if use_hf_ref else 6
            use_wavelet_branch = bool(getattr(ref_cfg, "use_wavelet_branch", True)) if ref_cfg is not None else True
            refiner_core = RefinerUNet(
                in_channels=in_ch_ref,
                base_channels=base_ch,
                use_wavelet_hf=use_hf_ref,
                hf_scale=self.hf_scale,
                use_wavelet_branch=use_wavelet_branch,
            ).to(self.device)
            self.refiner = maybe_data_parallel(refiner_core, device=self.device)
            print(
                f"=> Refiner enabled for joint training (base_channels={base_ch}, "
                f"wavelet_hf={'on' if use_hf_ref else 'off'}, "
                f"wavelet_branch={'on' if use_wavelet_branch else 'off'}, "
                f"in_channels={in_ch_ref})"
            )

        # ----------------------------------------------------
        # EMA model (shadow model)
        # ----------------------------------------------------
        self.use_ema = getattr(config.model, 'ema', True)
        self.ema_rate = getattr(config.model, 'ema_rate', 0.999)
        
        if self.use_ema:
            print(f"=> Initializing EMA model with rate={self.ema_rate}")
            # 创建 EMA 模型（结构完全相同，但不参与反向传播）
            ema_core = DiffusionUNet(self.model_config).to(self.device)
            self.model_ema = maybe_data_parallel(ema_core, device=self.device)
            # 初始化 EMA 模型参数为原模型参数的副本
            self.model_ema.load_state_dict(self.model.state_dict())
            # 设置 EMA 模型为评估模式，且不参与梯度计算
            self.model_ema.eval()
            for param in self.model_ema.parameters():
                param.requires_grad = False
        else:
            self.model_ema = None
            print("=> EMA disabled")

        # ----------------------------------------------------
        # Diffusion schedule
        # ----------------------------------------------------
        betas = get_beta_schedule(
            config.diffusion.beta_schedule,
            config.diffusion.beta_start,
            config.diffusion.beta_end,
            config.diffusion.num_diffusion_timesteps,
        )
        self.betas = torch.tensor(betas, device=self.device).float()
        self.num_timesteps = self.betas.shape[0]
        
        # 预计算 alphas 和 alpha_bar（标准LDM实现）
        # alpha_bar[t] 直接对应 timestep t
        # alpha_bar[0] 对应 t=0（完全无噪声），alpha_bar[T-1] 对应最后一个timestep
        alphas = 1.0 - self.betas
        self.alphas = alphas
        # 直接计算alpha_bar，索引t对应timestep t
        self.alpha_bar = torch.cumprod(alphas, dim=0)  # [T]，alpha_bar[t]对应timestep t
        
        # ----------------------------------------------------
        # Prediction type (v-prediction or epsilon-prediction)
        # ----------------------------------------------------
        self.prediction_type = getattr(config.diffusion, 'prediction_type', 'eps')
        if self.prediction_type not in ['eps', 'v']:
            raise ValueError(f"prediction_type must be 'eps' or 'v', got {self.prediction_type}")
        print(f"=> Using {self.prediction_type}-prediction")
        
        # ----------------------------------------------------
        # Sampling function (根据use_latent选择)
        # ----------------------------------------------------
        if self.use_latent:
            self.sampling_fn = (
                utils.sampling.generalized_steps_latent_concat
                if self.conditioning_mode in ["concat", "cat"]
                else utils.sampling.generalized_steps_latent
            )
        else:
            self.sampling_fn = (
                utils.sampling.generalized_steps_concat
                if self.conditioning_mode in ["concat", "cat"]
                else utils.sampling.generalized_steps
            )


    # ========================================================
    # Forward (used by training script)
    # ========================================================

    def forward(self, x):
        """
        Forward is NOT used for training loss.
        Kept only for nn.Module compatibility.
        """
        raise NotImplementedError(
            "Use noise_estimation_loss(...) for training."
        )


    # ========================================================
    # Training loss interface (called by trainer)
    # ========================================================

    def compute_loss(self, x, debug=False):
        """
        x: [B, 6, H, W]
           first 3 channels: conditional image
           last 3 channels: target image
        """
        if x.ndim == 5:
            x = x.flatten(0, 1)

        x = x.to(self.device)
        bsz = x.size(0)

        x_cond = x[:, :3]
        x_gt = x[:, 3:]

        if self.use_latent:
            # ---- VAE encode (deterministic) ----
            with torch.no_grad():
                vae_m = unwrap_model(self.vae)
                z_cond = vae_m.get_latents(x_cond, sample=False)
                z_gt = vae_m.get_latents(x_gt, sample=False)
        else:
            # ---- pixel space ----
            # 输入是 ToTensor() 的 [0,1]，扩散在 [-1,1] 上进行（与 restoration.py 的 inverse_data_transform 对齐）
            z_cond = (x_cond * 2.0 - 1.0).to(self.device)
            z_gt = (x_gt * 2.0 - 1.0).to(self.device)

        # -----------------------------------------------------
        # Forward HF conditioning (方案一)
        # - 在 concat-conditioning 下，额外拼接 HF(z_cond)
        # - 注意：这里在 latent/pixel 两种模式都支持（HF 直接在当前扩散空间计算）
        # -----------------------------------------------------
        z_cond_hf = None
        if self.enable_wavelet_hf and self.hf_in_diffusion and self.conditioning_mode in ["concat", "cat"]:
            from utils.sampling import wavelet_high_freq_map
            with torch.no_grad():
                z_cond_hf = wavelet_high_freq_map(z_cond, scale=self.hf_scale)

        # =====================================================
        # 关键诊断：latent 的尺度是否与扩散噪声匹配
        # =====================================================
        # 如果 z 的 std 很小（例如 0.1~0.3），而噪声 std=1，
        # 扩散会"相对过强地把细节当噪声抹掉"，表现为过平滑/纹理损失。
        # 这类问题通常只有在「VAE + 扩散」组合时才会暴露出来。
        # 注意：get_latents已经返回了scaled latent (z * scaling_factor)
        # 不需要再次乘以scaling_factor，否则会导致训练和采样时latent量级不一致
        # ---- diffusion ----
        noise = torch.randn_like(z_gt)
        # 标准LDM实现：训练时包含所有timestep [0, T-1]
        # t=0对应完全无噪声状态，也需要学习
        t = torch.randint(
            0, self.num_timesteps, (bsz,), device=self.device
        )

        # joint refiner 只在 latent 模式下有意义（stage1 decode->pixel）
        ref_cfg = getattr(self.config, "refiner", None)
        joint_train = (self.refiner is not None)
        return_z0_pred = bool(joint_train and self.use_latent)

        # 从配置中读取 SNR 加权参数
        diff_cfg = getattr(self.config, "diffusion", None)
        use_snr_weighting = bool(getattr(diff_cfg, "use_snr_weighting", True)) if diff_cfg is not None else True
        snr_gamma = float(getattr(diff_cfg, "snr_gamma", 5.0)) if diff_cfg is not None else 5.0
        
        # 从配置中读取 L1 损失权重
        latent_l1_weight = float(getattr(diff_cfg, "latent_l1_weight", 0.1)) if diff_cfg is not None else 0.1
        
        # 临时设置函数属性（用于 noise_estimation_loss 内部读取）
        noise_estimation_loss._use_snr_weighting = use_snr_weighting
        noise_estimation_loss._snr_gamma = snr_gamma
        noise_estimation_loss._latent_l1_weight = latent_l1_weight

        result = noise_estimation_loss(
            self.model, z_gt, z_cond, z_cond_hf, t, noise, self.betas, 
            self.alpha_bar, self.prediction_type,
            conditioning_mode=self.conditioning_mode,
            return_z0_pred=return_z0_pred
        )
        
        # 处理返回值： (loss, loss_dict) or (loss, loss_dict, z0_pred)
        loss_dict = {}
        z0_pred = None
        if isinstance(result, tuple):
            if len(result) == 3:
                loss, loss_dict, z0_pred = result
            else:
                loss, loss_dict = result
        else:
            loss = result

        # ----------------------------------------------------
        # Joint training: pixel-domain refiner loss (single-stage)
        # ----------------------------------------------------
        if joint_train and self.use_latent and z0_pred is not None:
            # decode z0_pred -> x_stage1 in [0,1]
            # 默认不把 refiner 的损失反传到扩散 UNet（更稳、也避免“必须先训好 stage1”的手工判断）
            backprop_to_diffusion = bool(getattr(ref_cfg, "backprop_to_diffusion", False)) if ref_cfg is not None else False
            z_for_decode = z0_pred if backprop_to_diffusion else z0_pred.detach()
            x_stage1 = unwrap_model(self.vae).decode(z_for_decode)
            # stage2
            x_refined = self.refiner(x_cond, x_stage1)

            # loss weights
            w_ref = float(getattr(ref_cfg, "loss_weight", 1.0)) if ref_cfg is not None else 1.0
            w_l1 = float(getattr(ref_cfg, "l1_weight", 1.0)) if ref_cfg is not None else 1.0
            w_grad = float(getattr(ref_cfg, "grad_weight", 0.1)) if ref_cfg is not None else 0.1
            w_whf = float(getattr(ref_cfg, "wavelet_hf_weight", 0.0)) if ref_cfg is not None else 0.0

            # pixel L1
            loss_l1 = torch.mean(torch.abs(x_refined - x_gt))

            # pixel gradient loss (Sobel)
            def _grad_loss(x_pred, x_true):
                sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                       device=x_pred.device, dtype=x_pred.dtype).view(1, 1, 3, 3)
                sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                       device=x_pred.device, dtype=x_pred.dtype).view(1, 1, 3, 3)
                c = x_pred.shape[1]
                sobel_x = sobel_x.repeat(c, 1, 1, 1)
                sobel_y = sobel_y.repeat(c, 1, 1, 1)
                xp = F.pad(x_pred, (1, 1, 1, 1), mode="replicate")
                xt = F.pad(x_true, (1, 1, 1, 1), mode="replicate")
                gpx = F.conv2d(xp, sobel_x, groups=c)
                gpy = F.conv2d(xp, sobel_y, groups=c)
                gtx = F.conv2d(xt, sobel_x, groups=c)
                gty = F.conv2d(xt, sobel_y, groups=c)
                gp = (gpx * gpx + gpy * gpy).clamp(min=1e-6).sqrt()
                gt = (gtx * gtx + gty * gty).clamp(min=1e-6).sqrt()
                return torch.mean(torch.abs(gp - gt))

            loss_grad_pix = _grad_loss(x_refined, x_gt)
            loss_refiner = w_l1 * loss_l1 + w_grad * loss_grad_pix

            # wavelet HF subband loss (LH/HL/HH) for frequency-branch supervision
            loss_whf = torch.tensor(0.0, device=x_refined.device, dtype=x_refined.dtype)
            if w_whf > 0:
                from utils.sampling import haar_dwt2
                _, lh_p, hl_p, hh_p, _, _ = haar_dwt2(x_refined)
                _, lh_g, hl_g, hh_g, _, _ = haar_dwt2(x_gt)
                # ensure same size (should match if H/W even; keep safe for edge cases)
                if lh_p.shape[-2:] != lh_g.shape[-2:]:
                    lh_p = F.interpolate(lh_p, size=lh_g.shape[-2:], mode="nearest")
                    hl_p = F.interpolate(hl_p, size=hl_g.shape[-2:], mode="nearest")
                    hh_p = F.interpolate(hh_p, size=hh_g.shape[-2:], mode="nearest")
                loss_whf = (lh_p - lh_g).abs().mean() + (hl_p - hl_g).abs().mean() + (hh_p - hh_g).abs().mean()
                loss_refiner = loss_refiner + w_whf * loss_whf

            loss = loss + w_ref * loss_refiner
            loss_dict = dict(loss_dict) if isinstance(loss_dict, dict) else {}
            loss_dict.update({
                "ref_total": float(loss_refiner.item()),
                "ref_l1": float(loss_l1.item()),
                "ref_grad": float(loss_grad_pix.item()),
                "ref_wavelet_hf": float(loss_whf.item()) if w_whf > 0 else 0.0,
                "ref_wavelet_hf_weight": float(w_whf),
                "ref_weight": float(w_ref),
                "ref_l1_weight": float(w_l1),
                "ref_grad_weight": float(w_grad),
                "ref_backprop_to_diffusion": float(1.0 if backprop_to_diffusion else 0.0),
            })
            # ✅ 确保 total 反映“diffusion + refiner”后的真实总损失
            loss_dict["total"] = float(loss.item())
        
        # 调试信息：只打印 diffusion MSE（以及 refiner）
        if debug and loss_dict:
            print(f"    DEBUG [loss breakdown]:")
            print(f"      MSE: {loss_dict.get('mse', 0):.6f}")
            if joint_train and self.use_latent:
                print(f"      Refiner: {loss_dict.get('ref_total', 0):.6f} (l1={loss_dict.get('ref_l1', 0):.6f}, grad={loss_dict.get('ref_grad', 0):.6f})")
            print(f"      Total: {loss_dict.get('total', loss.item()):.6f}")
        
        # 保存loss_dict到对象中，供外部访问
        self.last_loss_dict = loss_dict
        
        # 调试信息
        if debug:
            with torch.no_grad():
                # ✅ 添加 latent 统计信息
                print(f"    DEBUG [latent]: z_cond stats: mean={z_cond.mean():.4f}, std={z_cond.std():.4f}, "
                      f"range=[{z_cond.min():.4f}, {z_cond.max():.4f}]")
                print(f"    DEBUG [latent]: z_gt stats: mean={z_gt.mean():.4f}, std={z_gt.std():.4f}, "
                      f"range=[{z_gt.min():.4f}, {z_gt.max():.4f}]")
                print(f"    DEBUG [latent]: noise stats: mean={noise.mean():.4f}, std={noise.std():.4f}")
                
                # 标准LDM实现：直接使用t索引
                alpha_bar_t = self.alpha_bar.index_select(0, t).view(-1, 1, 1, 1)
                sqrt_alpha_bar_t = alpha_bar_t.sqrt()
                sqrt_one_minus_alpha_bar_t = (1.0 - alpha_bar_t).sqrt()
                z_t = sqrt_alpha_bar_t * z_gt + sqrt_one_minus_alpha_bar_t * noise
                print(f"    DEBUG [latent]: z_t stats: mean={z_t.mean():.4f}, std={z_t.std():.4f}, "
                      f"range=[{z_t.min():.4f}, {z_t.max():.4f}]")

                # 根据 conditioning_mode 调用模型（确保 debug 打印与真实训练一致）
                if self.conditioning_mode in ["concat", "cat"]:
                    if z_cond_hf is not None:
                        pred = self.model(torch.cat([z_t, z_cond, z_cond_hf], dim=1), t, z_cond=None)
                    else:
                        pred = self.model(torch.cat([z_t, z_cond], dim=1), t, z_cond=None)
                elif self.conditioning_mode in ["crossattn", "cross_attn", "cross_attention"]:
                    pred = self.model(z_t, t, z_cond=z_cond)
                else:
                    pred = self.model(z_t, t, z_cond=None)
                
                if self.prediction_type == 'eps':
                    print(f"    DEBUG [eps]: noise stats: mean={noise.mean():.4f}, std={noise.std():.4f}, "
                          f"pred stats: mean={pred.mean():.4f}, std={pred.std():.4f}, "
                          f"loss={loss.item():.6f}")
                else:  # v-prediction
                    alpha_t = sqrt_alpha_bar_t
                    sigma_t = sqrt_one_minus_alpha_bar_t
                    v_target = alpha_t * noise - sigma_t * z_gt
                    # ✅ 添加更详细的v-prediction调试信息
                    print(f"    DEBUG [v]: v_target stats: mean={v_target.mean():.4f}, std={v_target.std():.4f}, "
                          f"range=[{v_target.min():.4f}, {v_target.max():.4f}]")
                    print(f"    DEBUG [v]: v_pred stats: mean={pred.mean():.4f}, std={pred.std():.4f}, "
                          f"range=[{pred.min():.4f}, {pred.max():.4f}]")
                    print(f"    DEBUG [v]: loss={loss.item():.6f}, alpha_t={alpha_t.mean().item():.4f}, "
                          f"sigma_t={sigma_t.mean().item():.4f}")
                    
                    # ✅ 验证v-prediction恢复公式：从v恢复z0
                    z0_pred_from_v = alpha_t * z_t - sigma_t * pred
                    print(f"    DEBUG [v]: z0_pred_from_v stats: mean={z0_pred_from_v.mean():.4f}, "
                          f"std={z0_pred_from_v.std():.4f}, range=[{z0_pred_from_v.min():.4f}, {z0_pred_from_v.max():.4f}]")
                    print(f"    DEBUG [v]: z0_gt stats: mean={z_gt.mean():.4f}, std={z_gt.std():.4f}, "
                          f"range=[{z_gt.min():.4f}, {z_gt.max():.4f}]")
                    print(f"    DEBUG [v]: z0_pred vs z0_gt diff: mean={torch.mean(torch.abs(z0_pred_from_v - z_gt)).item():.6f}")
        
        # =====================================================
        # ✅ Conditioning 尺度匹配：确保 z_cond 与 z_gt 在同一量级
        # =====================================================
        # 问题：如果 z_cond 和 z_gt 的 std 差异很大，concat 后模型可能主要学习 z_t 而忽略 z_cond
        # 解决：将 z_cond 的 std 缩放到与 z_gt 一致（保持均值不变）
        # =====================================================
        cond_cfg = getattr(self.config, "conditioning", None)
        enable_scale_matching = bool(getattr(cond_cfg, "enable_scale_matching", True)) if cond_cfg is not None else True
        
        if enable_scale_matching and self.conditioning_mode in ["concat", "cat"]:
            with torch.no_grad():
                # 计算每个样本的 std（保持 batch 维度）
                z_gt_std = z_gt.std(dim=[1, 2, 3], keepdim=True).clamp(min=1e-6)  # [B, 1, 1, 1]
                z_cond_std = z_cond.std(dim=[1, 2, 3], keepdim=True).clamp(min=1e-6)  # [B, 1, 1, 1]
                
                # 计算缩放比例
                scale_ratio = z_gt_std / z_cond_std
                
                # 保持均值不变，只缩放 std
                z_cond_mean = z_cond.mean(dim=[1, 2, 3], keepdim=True)
                z_cond = (z_cond - z_cond_mean) * scale_ratio + z_cond_mean
                
                # 如果启用了 HF，也同步缩放
                if z_cond_hf is not None:
                    z_cond_hf_mean = z_cond_hf.mean(dim=[1, 2, 3], keepdim=True)
                    z_cond_hf = (z_cond_hf - z_cond_hf_mean) * scale_ratio + z_cond_hf_mean
                
                if debug:
                    zc_std_after = z_cond.std(dim=[1, 2, 3], keepdim=True).mean().item()
                    zg_std_after = z_gt.std(dim=[1, 2, 3], keepdim=True).mean().item()
                    print(f"    DEBUG [scale-matching]: z_cond std before={z_cond_std.mean().item():.4f}, after={zc_std_after:.4f}, z_gt std={zg_std_after:.4f}, ratio={scale_ratio.mean().item():.4f}")
        else:
            # 如果未启用尺度匹配，在 debug 模式下检查是否需要启用
            if debug and self.conditioning_mode in ["concat", "cat"]:
                with torch.no_grad():
                    zc_std = torch.std(z_cond, dim=[0, 2, 3], unbiased=False).mean().item()
                    zg_std = torch.std(z_gt, dim=[0, 2, 3], unbiased=False).mean().item()
                    std_ratio = zc_std / (zg_std + 1e-8)
                    
                    print(f"    DEBUG [latent-scale]: mean_std(z_cond)={zc_std:.4f}, mean_std(z_gt)={zg_std:.4f}, std_ratio={std_ratio:.4f}")
                    
                    if std_ratio < 0.5 or std_ratio > 2.0:
                        print(f"    ⚠️ WARNING: z_cond and z_gt std ratio is {std_ratio:.4f}!")
                        print(f"        This may cause conditioning to be overwhelmed. Consider enabling scale_matching.")
        
        return loss

    # ========================================================
    # EMA update
    # ========================================================

    def update_ema(self):
        """
        更新 EMA 模型参数
        θ_ema = β * θ_ema + (1 - β) * θ
        """
        if not self.use_ema or self.model_ema is None:
            return
        
        with torch.no_grad():
            # 获取原模型和 EMA 模型的状态字典
            model_state = self.model.state_dict()
            ema_state = self.model_ema.state_dict()
            
            # 更新每个参数
            for key in ema_state.keys():
                if key in model_state:
                    # ✅ 添加数值检查
                    if torch.isnan(model_state[key]).any() or torch.isinf(model_state[key]).any():
                        print(f"  ⚠️ Warning: NaN/Inf in model parameter {key}, skipping EMA update")
                        continue
                    
                    ema_state[key].mul_(self.ema_rate).add_(
                        model_state[key], alpha=1.0 - self.ema_rate
                    )

    # ========================================================
    # Sampling (used by validation / inference)
    # ========================================================

    @torch.no_grad()
    def sample(self, x_cond, z_init=None):
        """
        x_cond: [B, 3, H, W] in pixel space
        z_init: optional initial noise in latent space
        """
        x_cond = x_cond.to(self.device)

        if self.use_latent:
            # ---- encode condition ----
            z_cond = unwrap_model(self.vae).get_latents(x_cond, sample=False)
        else:
            # ---- pixel condition ([-1,1]) ----
            z_cond = x_cond * 2.0 - 1.0

        # Forward HF conditioning (方案一)：采样时必须与训练一致
        z_cond_hf = None
        if self.enable_wavelet_hf and self.hf_in_diffusion and self.conditioning_mode in ["concat", "cat"]:
            from utils.sampling import wavelet_high_freq_map
            z_cond_hf = wavelet_high_freq_map(z_cond, scale=self.hf_scale)

        # =====================================================
        # ✅ Conditioning 尺度匹配（与训练时保持一致）
        # =====================================================
        cond_cfg = getattr(self.config, "conditioning", None)
        enable_scale_matching = bool(getattr(cond_cfg, "enable_scale_matching", True)) if cond_cfg is not None else True
        
        if enable_scale_matching and self.conditioning_mode in ["concat", "cat"]:
            with torch.no_grad():
                # 采样时使用 z_cond 自身的统计量
                # 为了与训练一致，我们使用一个合理的参考 std
                z_cond_std = z_cond.std(dim=[1, 2, 3], keepdim=True).clamp(min=1e-6)
                # 参考值：训练时 z_gt 的典型 std（约 0.15-0.25）
                target_std = 0.2  # 可配置，但通常 0.2 是合理的
                
                # 如果 z_cond 的 std 明显小于目标值，进行缩放
                # 但不要过度缩放，保持相对稳定
                if z_cond_std.mean() < target_std * 0.7:
                    scale_ratio = (target_std / z_cond_std.clamp(min=1e-6)).clamp(max=2.0)  # 限制最大缩放 2 倍
                    z_cond_mean = z_cond.mean(dim=[1, 2, 3], keepdim=True)
                    z_cond = (z_cond - z_cond_mean) * scale_ratio + z_cond_mean
                    if z_cond_hf is not None:
                        z_cond_hf_mean = z_cond_hf.mean(dim=[1, 2, 3], keepdim=True)
                        z_cond_hf = (z_cond_hf - z_cond_hf_mean) * scale_ratio + z_cond_hf_mean

        if z_init is None:
            # ✅ 确保初始噪声的分布与训练时一致
            # 训练时使用 torch.randn_like(z_gt)，这里应该使用相同的分布
            z = torch.randn_like(z_cond)  # 这个应该是正确的，因为 z_cond 和 z_gt 的尺度一致
        else:
            z = z_init.to(self.device)

        # ---- DDIM / DDPM sampling ----
        skip = (
            self.config.diffusion.num_diffusion_timesteps
            // self.config.sampling.sampling_timesteps
        )
        # 采样序列：标准DDIM采样序列从大到小：[T-1, T-1-skip, ..., 1, 0]
        # 包含timestep 0（完全无噪声状态），符合标准LDM实现
        seq = list(range(self.num_timesteps - 1, -1, -skip))  # 包含0
        if seq[-1] != 0:
            seq.append(0)  # 确保包含timestep 0
        seq = sorted(seq, reverse=True)  # 确保从大到小排序：[T-1, T-1-skip, ..., 1, 0]

        # 从配置中获取eta参数（如果存在），默认为0.0（完全确定性DDIM）
        eta = getattr(self.config.sampling, 'eta', 0.0)
        
        # 验证/采样时使用 EMA 模型（如果启用）
        model_to_use = self.model_ema if (self.use_ema and self.model_ema is not None) else self.model

        # ----------------------------------------------------
        # Optional: Wavelet High-Frequency Projection Guidance (sampling-time)
        # 仅在 latent + concat-conditioning 下启用（因为该路径显式有 x0_t）
        # ----------------------------------------------------
        wg_cfg = getattr(self.config.sampling, "wavelet_guidance", None)
        wg_enable = bool(getattr(wg_cfg, "enable", False)) if wg_cfg is not None else False
        use_wavelet_guidance = bool(
            wg_enable and self.use_latent and self.conditioning_mode in ["concat", "cat"]
        )

        if use_wavelet_guidance:
            z = (
                self.sampling_fn(
                    z, z_cond, z_cond_hf, seq, model_to_use, self.betas,
                    eta=eta,
                    prediction_type=self.prediction_type,
                    alpha_bar=self.alpha_bar,
                    wavelet_guidance=wg_cfg,
                    vae=self.vae,
                    refiner=getattr(self, "refiner", None),
                    x_cond_pix=x_cond,
                )[0][-1]
            )
        else:
            z = (
                self.sampling_fn(
                    z, z_cond, z_cond_hf, seq, model_to_use, self.betas, 
                    eta=eta, prediction_type=self.prediction_type, alpha_bar=self.alpha_bar
                )[0][-1]
            )
        
        # ---- decode / return ----
        if self.use_latent:
            x = unwrap_model(self.vae).decode(z)  # [0,1]
            return x
        # 像素域：直接返回 [-1,1]，由 restoration.py 做 inverse_data_transform
        return z
    
    # ========================================================
    # Checkpoint loading (for evaluation)
    # ========================================================
    
    def load_ddm_ckpt(self, ckpt_path, ema=True):
        """
        加载检查点
        
        Args:
            ckpt_path: 检查点文件路径
            ema: 是否使用EMA模型加载权重（如果检查点中有EMA权重）
        """
        import utils.logging
        checkpoint = utils.logging.load_checkpoint(ckpt_path, self.device)
        
        # 加载原模型权重
        state_dict = checkpoint.get('state_dict', checkpoint.get('model', None))
        if state_dict is None:
            raise ValueError(f"No state_dict found in checkpoint: {ckpt_path}")

        # 兼容 DataParallel 保存（module. 前缀）
        state_dict = strip_module_prefix(state_dict)
        
        # 加载UNet权重
        try:
            unwrap_model(self.model).load_state_dict(state_dict, strict=True)
            print(f"  ✓ Model weights loaded from {ckpt_path}")
        except Exception as e:
            print(f"  ⚠ Warning: Failed to load model weights: {e}")
            raise

        # ----------------------------------------------------
        # 加载 Refiner（如果 checkpoint 中有 refiner_state_dict）
        # ----------------------------------------------------
        ref_state_dict = checkpoint.get("refiner_state_dict", None)
        if ref_state_dict is not None:
            try:
                # 如果当前实例还没创建 refiner，则在这里按配置创建
                if getattr(self, "refiner", None) is None:
                    ref_cfg = getattr(self.config, "refiner", None)
                    base_ch = int(getattr(ref_cfg, "base_channels", 64)) if ref_cfg is not None else 64
                    use_hf_ref = bool(self.enable_wavelet_hf and self.hf_in_refiner)
                    in_ch_ref = 9 if use_hf_ref else 6
                    use_wavelet_branch = bool(getattr(ref_cfg, "use_wavelet_branch", True)) if ref_cfg is not None else True
                    refiner_core = RefinerUNet(
                        in_channels=in_ch_ref,
                        base_channels=base_ch,
                        use_wavelet_hf=use_hf_ref,
                        hf_scale=self.hf_scale,
                        use_wavelet_branch=use_wavelet_branch,
                    ).to(self.device)
                    self.refiner = maybe_data_parallel(refiner_core, device=self.device)
                    print(
                        f"  ✓ Refiner module created for checkpoint load (base_channels={base_ch}, "
                        f"wavelet_hf={'on' if use_hf_ref else 'off'}, "
                        f"wavelet_branch={'on' if use_wavelet_branch else 'off'}, "
                        f"in_channels={in_ch_ref})"
                    )

                # 兼容 DataParallel 保存
                ref_state_dict = strip_module_prefix(ref_state_dict)
                unwrap_model(self.refiner).load_state_dict(ref_state_dict, strict=True)
                self.refiner.eval()
                print(f"  ✓ Refiner weights loaded from {ckpt_path}")
            except Exception as e:
                print(f"  ⚠ Warning: Failed to load refiner weights: {e}")
        
        # 加载EMA模型权重（如果存在且启用EMA）
        if ema and self.use_ema and self.model_ema is not None:
            ema_state_dict = checkpoint.get('ema_state_dict', None)
            if ema_state_dict is not None:
                ema_state_dict = strip_module_prefix(ema_state_dict)
                
                try:
                    unwrap_model(self.model_ema).load_state_dict(ema_state_dict, strict=True)
                    print(f"  ✓ EMA model weights loaded from {ckpt_path}")
                except Exception as e:
                    print(f"  ⚠ Warning: Failed to load EMA model weights: {e}")
            else:
                # 如果没有保存的EMA权重，用原模型权重初始化EMA
                self.model_ema.load_state_dict(self.model.state_dict())
                print(f"  ⚠ Warning: No EMA weights found, initialized EMA from model weights")
