import torch
import torch.nn.functional as F
from torchvision.transforms.functional import crop


# ============================================================
# Alpha utilities（保持你的接口，但数值语义标准）
# ============================================================

# ============================================================
# Haar Wavelet (DWT/IDWT) utilities
# - 仅实现 1-level 2D Haar（正交、易实现、无额外依赖）
# - 用于“只替换/融合高频子带”的投影引导
# ============================================================

def _pad_to_even_hw(x: torch.Tensor):
    """
    x: [B,C,H,W]
    返回：x_pad, (pad_h, pad_w)；pad 发生在 bottom/right
    """
    h, w = x.shape[-2], x.shape[-1]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0)
    # F.pad: (left, right, top, bottom)
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, (pad_h, pad_w)


def haar_dwt2(x: torch.Tensor):
    """
    1-level Haar DWT.
    输入 x: [B,C,H,W]
    输出: ll, lh, hl, hh, (pad_h, pad_w), (H, W)
    其中 ll/lh/hl/hh 的空间尺寸为 ceil(H/2), ceil(W/2)
    """
    x, (pad_h, pad_w) = _pad_to_even_hw(x)
    h0, w0 = x.shape[-2], x.shape[-1]
    # 2x2 分块
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]

    # Haar（/2 归一化；forward+inverse 互为逆）
    ll = (x00 + x01 + x10 + x11) * 0.5
    lh = (x00 - x01 + x10 - x11) * 0.5
    hl = (x00 + x01 - x10 - x11) * 0.5
    hh = (x00 - x01 - x10 + x11) * 0.5

    return ll, lh, hl, hh, (pad_h, pad_w), (h0 - pad_h, w0 - pad_w)


def haar_idwt2(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
    out_hw=None,
):
    """
    1-level Haar inverse DWT.
    ll/lh/hl/hh: [B,C,H2,W2]
    out_hw: (H,W) to crop back (用于处理 odd padding)
    """
    # 逆变换（✅可微实现：避免 inplace slice assign 影响 autograd）
    x00 = (ll + lh + hl + hh) * 0.5
    x01 = (ll - lh + hl - hh) * 0.5
    x10 = (ll + lh - hl - hh) * 0.5
    x11 = (ll - lh - hl + hh) * 0.5

    # interleave without inplace setitem
    # [B,C,H2,W2] -> [B,C,H2,W2,2,2] -> [B,C,2H2,2W2]
    x = torch.stack(
        [
            torch.stack([x00, x01], dim=-1),
            torch.stack([x10, x11], dim=-1),
        ],
        dim=-2,
    )  # [B,C,H2,W2,2,2]
    x = x.permute(0, 1, 2, 4, 3, 5).contiguous().view(ll.shape[0], ll.shape[1], ll.shape[2] * 2, ll.shape[3] * 2)

    if out_hw is not None:
        oh, ow = int(out_hw[0]), int(out_hw[1])
        x = x[:, :, :oh, :ow]
    return x


def _get_vae_module(vae):
    """
    兼容 nn.DataParallel / 普通模块
    """
    return vae.module if hasattr(vae, "module") else vae


# ============================================================
# Forward HF conditioning utilities
# - 从任意 feature map (pixel/latent) 提取 Haar 小波高频分量，并重建回原尺寸
# - 用于“方案一：从前往后传递 HF 信息”作为显式条件
# ============================================================

def wavelet_high_freq_map(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """
    提取 Haar 高频并重建到原尺寸：
      x_hf = IDWT(LL=0, LH, HL, HH)

    Args:
        x: [B,C,H,W] 任意连续特征（像素或 latent）
        scale: 额外缩放系数（默认 1.0）

    Returns:
        x_hf: [B,C,H,W] 高频重建图（包含正负值）
    """
    ll, lh, hl, hh, _, out_hw = haar_dwt2(x)
    ll0 = torch.zeros_like(ll)
    x_hf = haar_idwt2(ll0, lh, hl, hh, out_hw=out_hw)
    if scale is not None and float(scale) != 1.0:
        x_hf = x_hf * float(scale)
    return x_hf

def compute_alpha(beta, t):
    """
    标准LDM实现：计算alpha_bar
    beta: [T]
    t: LongTensor [B]，范围[0, T-1]
    返回：alpha_bar[t]，对应timestep t
    """
    assert t.dtype == torch.long
    # 标准LDM实现：直接计算alpha_bar，t直接索引
    alpha_bar = (1 - beta).cumprod(dim=0)  # [T]，alpha_bar[t]对应timestep t
    return alpha_bar[t].view(-1, 1, 1, 1)


def _index_alpha_bar(alpha_bar: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    alpha_bar: [T]
    t: [B] long
    returns: [B,1,1,1]
    """
    return alpha_bar.index_select(0, t).view(-1, 1, 1, 1)


# ============================================================
# DDIM sampling（标准 eps/v-pred，不做任何 clamp / transform）
# ============================================================

@torch.no_grad()
def generalized_steps(
    x,
    x_cond,
    x_cond_hf,
    seq,
    model,
    b,
    eta=0.0,
    prediction_type="eps",
    alpha_bar=None,
):
    """
    像素域 DDIM（与 latent 版本同公式，只是张量语义是像素/特征）：
    - x:      x_t
    - x_cond: 条件（用于 cross-attn 路径时作为 context）
    """
    n = x.size(0)
    device = x.device
    seq_next = list(seq[1:]) + [-1]

    xs = [x]
    x0_preds = []

    for i, j in zip(seq, seq_next):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        next_t = torch.full((n,), j, device=device, dtype=torch.long)

        if alpha_bar is not None:
            at = _index_alpha_bar(alpha_bar, t)
            at_next = torch.ones_like(at) if j == -1 else _index_alpha_bar(alpha_bar, next_t)
        else:
            at = compute_alpha(b, t)
            at_next = torch.ones_like(at) if j == -1 else compute_alpha(b, next_t)

        xt = xs[-1]

        # cross-attn conditioning：把 x_cond 作为 context 传入
        # x_cond_hf 在该模式下不使用（仅 concat-conditioning 使用）
        pred = model(xt, t, z_cond=x_cond)
        assert torch.isfinite(pred).all(), f"NaN/Inf in model output at step {i}"

        if prediction_type == "eps":
            et = pred
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt().clamp(min=1e-8)
        elif prediction_type == "v":
            alpha_t = at.sqrt()
            sigma_t = (1 - at).sqrt()
            v_pred = pred
            x0_t = alpha_t * xt - sigma_t * v_pred
            et = sigma_t * xt + alpha_t * v_pred
            if torch.isnan(x0_t).any() or torch.isinf(x0_t).any():
                x0_t = torch.nan_to_num(x0_t, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError(f"Unknown prediction_type: {prediction_type}")

        assert torch.isfinite(x0_t).all(), f"NaN/Inf in x0_t at step {i}"
        x0_preds.append(x0_t)

        if j == -1:
            xt_next = x0_t
        else:
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at).clamp(min=1e-8)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).clamp(min=0.0).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et

        assert torch.isfinite(xt_next).all(), f"NaN/Inf in xt_next at step {i}"
        xs.append(xt_next)

    return xs, x0_preds


@torch.no_grad()
def generalized_steps_concat(
    x,
    x_cond,
    x_cond_hf,
    seq,
    model,
    b,
    eta=0.0,
    prediction_type="eps",
    alpha_bar=None,
):
    """
    像素域 concat-conditioning DDIM：
    - model 输入为 cat([x_t, x_cond], dim=1)
    - model 输出仍为对 x_t 的 eps/v 预测（通道数=channels）
    """
    n = x.size(0)
    device = x.device
    seq_next = list(seq[1:]) + [-1]

    xs = [x]
    x0_preds = []

    for i, j in zip(seq, seq_next):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        next_t = torch.full((n,), j, device=device, dtype=torch.long)

        if alpha_bar is not None:
            at = _index_alpha_bar(alpha_bar, t)
            at_next = torch.ones_like(at) if j == -1 else _index_alpha_bar(alpha_bar, next_t)
        else:
            at = compute_alpha(b, t)
            at_next = torch.ones_like(at) if j == -1 else compute_alpha(b, next_t)

        xt = xs[-1]

        # concat-conditioning：可选追加 HF 条件（方案一）
        if x_cond_hf is not None:
            model_in = torch.cat([xt, x_cond, x_cond_hf], dim=1)
        else:
            model_in = torch.cat([xt, x_cond], dim=1)
        pred = model(model_in, t)
        assert torch.isfinite(pred).all(), f"NaN/Inf in model output at step {i}"

        if prediction_type == "eps":
            et = pred
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt().clamp(min=1e-8)
        elif prediction_type == "v":
            alpha_t = at.sqrt()
            sigma_t = (1 - at).sqrt()
            v_pred = pred
            x0_t = alpha_t * xt - sigma_t * v_pred
            et = sigma_t * xt + alpha_t * v_pred
            if torch.isnan(x0_t).any() or torch.isinf(x0_t).any():
                x0_t = torch.nan_to_num(x0_t, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError(f"Unknown prediction_type: {prediction_type}")

        assert torch.isfinite(x0_t).all(), f"NaN/Inf in x0_t at step {i}"
        x0_preds.append(x0_t)

        if j == -1:
            xt_next = x0_t
        else:
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at).clamp(min=1e-8)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).clamp(min=0.0).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et

        assert torch.isfinite(xt_next).all(), f"NaN/Inf in xt_next at step {i}"
        xs.append(xt_next)

    return xs, x0_preds


@torch.no_grad()
def generalized_steps_latent(
    x,
    x_cond,
    x_cond_hf,
    seq,
    model,
    b,
    eta=0.0,
    prediction_type="eps",
    alpha_bar=None,
):
    n = x.size(0)
    device = x.device
    # seq是从大到小的序列：[T-1, T-1-skip, ..., 1, 0]
    # seq_next是seq的下一个timestep，最后一个的下一个是-1（表示完全无噪声，即timestep 0之后）
    seq_next = list(seq[1:]) + [-1]

    xs = [x]
    x0_preds = []

    # 注意：compute_alpha函数会从betas重新计算alpha_bar，所以alpha_bar参数在这里主要是为了兼容性
    # 实际的alpha_bar计算在compute_alpha函数内部完成

    # 直接使用从大到小的序列，不需要reverse
    for i, j in zip(seq, seq_next):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        next_t = torch.full((n,), j, device=device, dtype=torch.long)

        # 标准LDM实现：直接使用t索引alpha_bar
        # 当next_t=-1时，表示到达timestep 0（完全无噪声），alpha_bar应该为1.0
        if alpha_bar is not None:
            at = _index_alpha_bar(alpha_bar, t)
            # 到达 timestep 0 之后（j=-1）等价于 alpha_bar=1
            at_next = torch.ones_like(at) if j == -1 else _index_alpha_bar(alpha_bar, next_t)
        else:
            if j == -1:
                at_next = torch.ones_like(compute_alpha(b, torch.zeros(1, device=device, dtype=torch.long)))
            else:
                at_next = compute_alpha(b, next_t)
            at = compute_alpha(b, t)

        xt = xs[-1]

        # ✅ 修改：不再concat z_cond，只传递z_t，z_cond作为单独参数
        # x_cond_hf 在该模式下不使用（仅 concat-conditioning 使用）
        pred = model(xt, t, z_cond=x_cond)

        # 如果这里 NaN，说明训练或公式已经崩了
        assert torch.isfinite(pred).all(), f"NaN/Inf in model output at step {i}"

        # 根据prediction_type处理预测
        if prediction_type == "eps":
            # Epsilon-prediction: 直接预测噪声
            et = pred
            # 从epsilon预测x_0: x_0 = (x_t - sqrt(1 - alpha_bar_t) * epsilon) / sqrt(alpha_bar_t)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt().clamp(min=1e-8)
        elif prediction_type == "v":
            # V-prediction: v = alpha_t * epsilon - sigma_t * x_0
            # 其中 alpha_t = sqrt(alpha_bar_t), sigma_t = sqrt(1 - alpha_bar_t)
            # 标准LDM推导：
            # 从 x_t = alpha_t * x_0 + sigma_t * epsilon 和 v = alpha_t * epsilon - sigma_t * x_0
            # 可以推导出：
            # x_0 = alpha_t * x_t - sigma_t * v
            # epsilon = sigma_t * x_t + alpha_t * v
            alpha_t = at.sqrt()
            sigma_t = (1 - at).sqrt()
            v_pred = pred
            
            # ✅ 标准 LDM v-prediction 公式（已验证正确）
            x0_t = alpha_t * xt - sigma_t * v_pred
            
            # 从 v 推导 epsilon（用于后续采样步骤）
            et = sigma_t * xt + alpha_t * v_pred
        else:
            raise ValueError(f"Unknown prediction_type: {prediction_type}")

        # ✅ 对于 v-prediction，标准 LDM 实现通常不对 x0_t 进行 clip
        # 只在数值异常时进行保护性处理
        if prediction_type == "v":
            # 只处理 NaN/Inf，不进行范围 clip（让模型自然学习）
            # 标准 LDM 实现中，v-prediction 不需要对 x0_t 进行 clip
            if torch.isnan(x0_t).any() or torch.isinf(x0_t).any():
                # 只在出现异常值时进行保护
                x0_t = torch.nan_to_num(x0_t, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            # 对于 epsilon-prediction，也可以添加类似的保护
            pass

        assert torch.isfinite(x0_t).all(), f"NaN/Inf in x0_t at step {i}"
        x0_preds.append(x0_t)

        # 如果next_t是-1（表示到达timestep 0），直接使用预测的x_0
        if j == -1:
            # 到达完全无噪声状态，直接使用预测的x_0
            xt_next = x0_t
        else:
            # 标准DDIM步骤
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at).clamp(min=1e-8)).sqrt()
            # DDIM c2: 确保非负后再开方
            c2 = ((1 - at_next) - c1 ** 2).clamp(min=0.0).sqrt()

            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
        
        assert torch.isfinite(xt_next).all(), f"NaN/Inf in xt_next at step {i}"

        xs.append(xt_next)

    return xs, x0_preds


# ============================================================
# DDIM sampling (latent, concat-conditioning baseline)
# - model 输入为 cat([z_t, z_cond], dim=1)
# - model 输出仍然是对 z_t 的 eps / v 预测（通道数=latent_ch）
# ============================================================

@torch.no_grad()
def generalized_steps_latent_concat(
    x,
    x_cond,
    x_cond_hf,
    seq,
    model,
    b,
    eta=0.0,
    prediction_type="eps",
    alpha_bar=None,
    # ---- wavelet projection guidance (optional) ----
    wavelet_guidance=None,
    vae=None,
    refiner=None,
    x_cond_pix=None,
):
    """
    用“拼接条件”的方式做 latent DDIM：
    - 这是 restoration 任务里最稳的 conditioning 形式之一（很难出现“条件没用上”却不报错）。
    - 如果 concat 版本能明显恢复纹理，而 cross-attn 版本不行，几乎可以判定问题在 conditioning 注入路径。
    """
    n = x.size(0)
    device = x.device
    seq_next = list(seq[1:]) + [-1]

    xs = [x]
    x0_preds = []

    # wavelet guidance: 小工具（兼容 dict / AttrDict）
    wg = wavelet_guidance
    def _wg_get(key, default=None):
        if wg is None:
            return default
        if isinstance(wg, dict):
            return wg.get(key, default)
        return getattr(wg, key, default)

    wg_enable = bool(_wg_get("enable", False))
    wg_last_k = int(_wg_get("last_k_steps", 0) or 0)
    wg_t_leq = _wg_get("t_leq", None)
    wg_hf_source = str(_wg_get("hf_source", "refiner")).lower()
    wg_hf_blend = float(_wg_get("hf_blend", 1.0))
    wg_latent_blend = float(_wg_get("latent_blend", 1.0))
    wg_pixel_blend = float(_wg_get("pixel_blend", 1.0))
    wg_levels = int(_wg_get("levels", 1) or 1)
    wg_encode_every = int(_wg_get("encode_every", 1) or 1)

    if wg_levels != 1 and wg_enable:
        raise ValueError("wavelet_guidance.levels currently only supports 1 (Haar 1-level).")

    for step_idx, (i, j) in enumerate(zip(seq, seq_next)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        next_t = torch.full((n,), j, device=device, dtype=torch.long)

        if alpha_bar is not None:
            at = _index_alpha_bar(alpha_bar, t)
            at_next = torch.ones_like(at) if j == -1 else _index_alpha_bar(alpha_bar, next_t)
        else:
            if j == -1:
                at_next = torch.ones_like(compute_alpha(b, torch.zeros(1, device=device, dtype=torch.long)))
            else:
                at_next = compute_alpha(b, next_t)
            at = compute_alpha(b, t)

        xt = xs[-1]

        # concat-conditioning：只在模型输入处拼接
        # 方案一：可选追加 HF(x_cond) 作为显式条件
        if x_cond_hf is not None:
            model_in = torch.cat([xt, x_cond, x_cond_hf], dim=1)
        else:
            model_in = torch.cat([xt, x_cond], dim=1)
        pred = model(model_in, t)
        assert torch.isfinite(pred).all(), f"NaN/Inf in model output at step {i}"

        if prediction_type == "eps":
            et = pred
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt().clamp(min=1e-8)
        elif prediction_type == "v":
            alpha_t = at.sqrt()
            sigma_t = (1 - at).sqrt()
            v_pred = pred
            x0_t = alpha_t * xt - sigma_t * v_pred
            et = sigma_t * xt + alpha_t * v_pred
            if torch.isnan(x0_t).any() or torch.isinf(x0_t).any():
                x0_t = torch.nan_to_num(x0_t, nan=0.0, posinf=0.0, neginf=0.0)
        else:
            raise ValueError(f"Unknown prediction_type: {prediction_type}")

        # =====================================================
        # Wavelet High-Frequency Projection Guidance (optional)
        # - 在 latent DDIM 的 x0 预测上做：decode -> (DWT) -> HF 替换/融合 -> (IDWT) -> encode -> 回写 x0_t
        # - 默认仅建议在最后 K 步启用，避免高噪声阶段引入伪纹理
        # =====================================================
        if wg_enable and vae is not None and x_cond_pix is not None:
            apply = False
            if wg_last_k > 0:
                apply = step_idx >= max(0, len(seq) - wg_last_k)
            elif wg_t_leq is not None:
                apply = int(i) <= int(wg_t_leq)

            # encode_every: 进一步减少 encode/decode 频率（比如每2步一次）
            if apply and wg_encode_every > 1:
                apply = ((step_idx % wg_encode_every) == 0)

            if apply:
                vae_m = _get_vae_module(vae)

                # decode latent x0 -> pixel [0,1]
                x0_pix = vae_m.decode(x0_t).clamp(0.0, 1.0)

                # 选择高频来源
                if wg_hf_source in ["refiner", "stage2", "pixel_refiner"]:
                    if refiner is None:
                        apply = False
                    else:
                        x_src = refiner(x_cond_pix, x0_pix).clamp(0.0, 1.0)
                elif wg_hf_source in ["cond", "x_cond", "condition", "input"]:
                    x_src = x_cond_pix.clamp(0.0, 1.0)
                else:
                    # fallback：不做任何投影
                    apply = False

                if apply:
                    # DWT: keep LL(x0_pix), replace/blend HF from x_src
                    ll0, lh0, hl0, hh0, _, out_hw = haar_dwt2(x0_pix)
                    lls, lhs, hls, hhs, _, _ = haar_dwt2(x_src)
                    
                    # 确保源图像的子带尺寸与目标图像的子带尺寸一致
                    if lhs.shape[2:] != lh0.shape[2:]:
                        lhs = F.interpolate(lhs, size=lh0.shape[2:], mode='bilinear', align_corners=False)
                    if hls.shape[2:] != hl0.shape[2:]:
                        hls = F.interpolate(hls, size=hl0.shape[2:], mode='bilinear', align_corners=False)
                    if hhs.shape[2:] != hh0.shape[2:]:
                        hhs = F.interpolate(hhs, size=hh0.shape[2:], mode='bilinear', align_corners=False)

                    lam_hf = float(max(0.0, min(1.0, wg_hf_blend)))
                    lh = (1.0 - lam_hf) * lh0 + lam_hf * lhs
                    hl = (1.0 - lam_hf) * hl0 + lam_hf * hls
                    hh = (1.0 - lam_hf) * hh0 + lam_hf * hhs

                    x_proj = haar_idwt2(ll0, lh, hl, hh, out_hw=out_hw).clamp(0.0, 1.0)

                    lam_pix = float(max(0.0, min(1.0, wg_pixel_blend)))
                    if lam_pix < 1.0:
                        x_proj = ((1.0 - lam_pix) * x0_pix + lam_pix * x_proj).clamp(0.0, 1.0)

                    # encode back to latent
                    z_proj = vae_m.get_latents(x_proj, sample=False)
                    lam_lat = float(max(0.0, min(1.0, wg_latent_blend)))
                    x0_t = (1.0 - lam_lat) * x0_t + lam_lat * z_proj

                    # ✅ 数学一致性：DDIM 更新用到了 (x0_t, et)。
                    # 上面我们对 x0_t 做了投影修正，因此需要同步重算 epsilon(et)，使其满足：
                    #   x_t = sqrt(alpha_bar_t) * x0_t + sqrt(1-alpha_bar_t) * eps
                    # 否则会出现“x0 被改了但噪声方向没改”的不一致更新。
                    alpha_t = at.sqrt()
                    sigma_t = (1 - at).sqrt().clamp(min=1e-8)
                    et = (xt - alpha_t * x0_t) / sigma_t

        assert torch.isfinite(x0_t).all(), f"NaN/Inf in x0_t at step {i}"
        x0_preds.append(x0_t)

        if j == -1:
            xt_next = x0_t
        else:
            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at).clamp(min=1e-8)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).clamp(min=0.0).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et

        assert torch.isfinite(xt_next).all(), f"NaN/Inf in xt_next at step {i}"
        xs.append(xt_next)

    return xs, x0_preds


# ============================================================
# Overlapping latent DDIM（不做 data_transform）
# ============================================================

@torch.no_grad()
def generalized_steps_latent_overlapping(
    x,
    x_cond,
    seq,
    model,
    b,
    eta=0.0,
    corners=None,
    p_size=None,
    manual_batching=True,
):
    n = x.size(0)
    device = x.device
    # seq是从大到小的序列：[T-1, T-1-skip, ..., 1, 0]
    # seq_next是seq的下一个timestep，最后一个的下一个是-1（表示完全无噪声，即timestep 0之后）
    seq_next = list(seq[1:]) + [-1]

    xs = [x]
    x0_preds = []

    x_grid_mask = torch.zeros_like(x_cond, device=device)

    for (hi, wi) in corners:
        x_grid_mask[:, :, hi:hi + p_size, wi:wi + p_size] += 1
    x_grid_mask = torch.clamp(x_grid_mask, min=1.0)

    # 直接使用从大到小的序列，不需要reverse
    for i, j in zip(seq, seq_next):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        next_t = torch.full((n,), j, device=device, dtype=torch.long)

        # 标准LDM实现：直接使用t索引alpha_bar
        # 当next_t=-1时，表示到达timestep 0（完全无噪声），alpha_bar应该为1.0
        at = compute_alpha(b, t)
        if j == -1:
            # 到达timestep 0，alpha_bar应该为1.0（完全无噪声）
            at_next = torch.ones_like(at)
        else:
            at_next = compute_alpha(b, next_t)

        xt = xs[-1]
        et_output = torch.zeros_like(x_cond, device=device)

        if manual_batching:
            batch = 64
            xt_patches = torch.cat(
                [crop(xt, hi, wi, p_size, p_size) for (hi, wi) in corners], dim=0
            )
            cond_patches = torch.cat(
                [crop(x_cond, hi, wi, p_size, p_size) for (hi, wi) in corners], dim=0
            )

            for k in range(0, len(corners), batch):
                # ✅ 修改：不再concat，只传递xt_patches，cond_patches作为单独参数
                out = model(
                    xt_patches[k:k + batch],
                    t,
                    z_cond=cond_patches[k:k + batch]
                )
                assert torch.isfinite(out).all(), f"NaN in UNet output at step {i}"

                for idx, (hi, wi) in enumerate(corners[k:k + batch]):
                    et_output[0, :, hi:hi + p_size, wi:wi + p_size] += out[idx]
        else:
            for (hi, wi) in corners:
                # ✅ 修改：不再concat，只传递patch，cond_patch作为单独参数
                patch = model(
                    crop(xt, hi, wi, p_size, p_size),
                    t,
                    z_cond=crop(x_cond, hi, wi, p_size, p_size)
                )
                assert torch.isfinite(patch).all(), f"NaN in UNet output at step {i}"
                et_output[:, :, hi:hi + p_size, wi:wi + p_size] += patch

        et = et_output / x_grid_mask

        # sqrt分母：防止除零
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt().clamp(min=1e-8)
        x0_preds.append(x0_t)

        c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
        # DDIM c2: 确保非负后再开方
        c2 = ((1 - at_next) - c1 ** 2).clamp(min=0.0).sqrt()

        xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
        xs.append(xt_next)

    return xs, x0_preds
