import torch
import utils
import os
from utils.model_utils import unwrap_model


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class DiffusiveRestoration:
    def __init__(self, diffusion, config):
        super(DiffusiveRestoration, self).__init__()
        self.config = config
        self.diffusion = diffusion
        self.refiner = None

        # 判断预训练模型是否存在
        pretrained_model_path = self.config.training.resume + '.pth.tar'
        assert os.path.isfile(pretrained_model_path), ('pretrained diffusion model path is wrong!')
        self.diffusion.load_ddm_ckpt(pretrained_model_path, ema=True)
        self.diffusion.model.eval()

        # ---------------------------------------------------------
        # Stage-2: pixel-domain refiner (optional)
        # 仅保留“联合训练/随 ddm checkpoint 一起保存”的 refiner，避免外部加载逻辑的冗余分支。
        # ---------------------------------------------------------
        if getattr(self.diffusion, "refiner", None) is not None:
            self.refiner = self.diffusion.refiner
            self.refiner.eval()
            print("  ✓ Using refiner from diffusion checkpoint (joint-training refiner)")

    @torch.no_grad()
    def _conditioning_sensitivity_test(self, val_loader):
        """
        定位实验：固定同一个 latent 初始噪声 z_init，分别用不同 x_cond 采样，看输出差异。
        如果输出差异很小，说明 conditioning 没生效/被淹没（常见导致“过平滑、纹理缺失”）。
        """
        enabled = getattr(self.config.sampling, 'condition_sensitivity_test', False)
        if not enabled:
            return

        save_root = os.path.join(self.config.data.test_save_dir, "conditioning_sensitivity_test")
        os.makedirs(save_root, exist_ok=True)

        # =========================================================
        # 收集候选样本：默认取前 K 张，并挑选“差异最大”的两张 cond
        # 避免刚好取到两张很像的图导致误判 conditioning 无效。
        # =========================================================
        pool_k = int(getattr(self.config.sampling, 'condition_sensitivity_pool', 8))
        pool_k = max(pool_k, 2)

        cond_list, gt_list, id_list = [], [], []
        for x, y in val_loader:
            x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x_cond = x[:, :3, :, :]
            x_gt = x[:, 3:, :, :]

            for b in range(x_cond.shape[0]):
                cond_list.append(x_cond[b:b + 1])
                gt_list.append(x_gt[b:b + 1])
                if isinstance(y, (list, tuple)) and len(y) > b:
                    id_list.append(str(y[b]))
                else:
                    id_list.append(str(y))
                if len(cond_list) >= pool_k:
                    break
            if len(cond_list) >= pool_k:
                break

        if len(cond_list) < 2:
            print("  ⚠️ conditioning_sensitivity_test: not enough samples in val_loader (need >=2).")
            return

        # 计算 cond 间差异（在低分辨率下加速），挑最大的一对
        # 用像素空间 x_cond 的差异作为 proxy（更直观，也不依赖 VAE）
        def _down(x):
            # x: [1,3,H,W] -> 统一到 64x64 以便快速比较
            import torch.nn.functional as F
            return F.interpolate(x, size=(64, 64), mode="area")

        cond_small = torch.cat([_down(c) for c in cond_list], dim=0)  # [K,3,64,64]
        # L1 距离矩阵（只算上三角）
        best_i, best_j, best_d = 0, 1, -1.0
        for i in range(cond_small.shape[0]):
            for j in range(i + 1, cond_small.shape[0]):
                d = torch.mean(torch.abs(cond_small[i] - cond_small[j])).item()
                if d > best_d:
                    best_d = d
                    best_i, best_j = i, j

        # 移动到设备
        x_cond_a = cond_list[best_i].to(self.diffusion.device)
        x_cond_b = cond_list[best_j].to(self.diffusion.device)
        x_gt_a = gt_list[best_i].to(self.diffusion.device)
        x_gt_b = gt_list[best_j].to(self.diffusion.device)
        id_a = id_list[best_i]
        id_b = id_list[best_j]

        # 固定同一个 z_init（latent 或像素扩散空间）
        if self.diffusion.use_latent:
            vae_m = unwrap_model(self.diffusion.vae)
            z_cond_a = vae_m.get_latents(x_cond_a, sample=False)
            z_cond_b = vae_m.get_latents(x_cond_b, sample=False)
            z_init = torch.randn_like(z_cond_a)
        else:
            # 像素空间扩散：扩散空间是 [-1,1]，条件也会在 ddm.sample 内转到 [-1,1]
            z_cond_a = x_cond_a * 2.0 - 1.0
            z_cond_b = x_cond_b * 2.0 - 1.0
            z_init = torch.randn_like(z_cond_a)

        # =========================================================
        # 更硬核定位：直接测 UNet 对 condition 的敏感性（pred-level）
        # 在同一个 xt / t 下：
        # - pred(cond_a) vs pred(cond_b)
        # - pred(cond_a) vs pred(zero_cond)
        # 如果 pred(cond_a) vs pred(cond_b) 很小，说明“不同条件对预测几乎没影响”
        # 如果 pred(cond_a) vs pred(zero_cond) 很大，但 pred(cond_a) vs pred(cond_b) 很小，
        # 说明模型可能只学会“有没有条件”而没学会“条件内容差异”。
        # =========================================================
        try:
            model_to_use = self.diffusion.model_ema if (getattr(self.diffusion, "use_ema", False) and getattr(self.diffusion, "model_ema", None) is not None) else self.diffusion.model
            # DataParallel 下直接用 .module，避免 kwargs(None) scatter/replicate 的不确定性
            model_core = model_to_use.module if hasattr(model_to_use, "module") else model_to_use
            device = z_init.device
            # 选一个高噪声 timestep（T-1）最能体现“条件是否影响去噪方向”
            t_probe = torch.full((1,), int(self.diffusion.num_timesteps - 1), device=device, dtype=torch.long)
            xt_probe = z_init

            # 以 “zero condition” 作为 uncond proxy（比传 None 更稳定，也更符合 restoration 任务）
            z_cond_zero = torch.zeros_like(z_cond_a)

            mode = str(getattr(self.diffusion, "conditioning_mode", "crossattn")).lower()
            if mode in ["concat", "cat"]:
                # Forward HF conditioning (方案一)：若 diffusion 侧启用，则 concat 需要额外拼 HF(z_cond)
                z_cond_hf_a = None
                z_cond_hf_b = None
                z_cond_hf_z = None
                if bool(getattr(self.diffusion, "enable_wavelet_hf", False)) and bool(getattr(self.diffusion, "hf_in_diffusion", False)):
                    from utils.sampling import wavelet_high_freq_map
                    z_cond_hf_a = wavelet_high_freq_map(z_cond_a, scale=float(getattr(self.diffusion, "hf_scale", 1.0)))
                    z_cond_hf_b = wavelet_high_freq_map(z_cond_b, scale=float(getattr(self.diffusion, "hf_scale", 1.0)))
                    z_cond_hf_z = wavelet_high_freq_map(z_cond_zero, scale=float(getattr(self.diffusion, "hf_scale", 1.0)))

                if z_cond_hf_a is not None:
                    pred_a = model_core(torch.cat([xt_probe, z_cond_a, z_cond_hf_a], dim=1), t_probe, z_cond=None)
                    pred_b = model_core(torch.cat([xt_probe, z_cond_b, z_cond_hf_b], dim=1), t_probe, z_cond=None)
                    pred_z = model_core(torch.cat([xt_probe, z_cond_zero, z_cond_hf_z], dim=1), t_probe, z_cond=None)
                else:
                    pred_a = model_core(torch.cat([xt_probe, z_cond_a], dim=1), t_probe, z_cond=None)
                    pred_b = model_core(torch.cat([xt_probe, z_cond_b], dim=1), t_probe, z_cond=None)
                    pred_z = model_core(torch.cat([xt_probe, z_cond_zero], dim=1), t_probe, z_cond=None)
            else:
                pred_a = model_core(xt_probe, t_probe, z_cond=z_cond_a)
                pred_b = model_core(xt_probe, t_probe, z_cond=z_cond_b)
                pred_z = model_core(xt_probe, t_probe, z_cond=z_cond_zero)
            
            pred_ab_mean = (pred_a - pred_b).abs().mean().item()
            pred_az_mean = (pred_a - pred_z).abs().mean().item()
            pred_a_std = pred_a.std().item()
            pred_z_std = pred_z.std().item()

            print("  [cond-pred probe @ t=T-1]")
            print(f"    mode={mode}")
            print(f"    |pred(cond_a) - pred(cond_b)| mean={pred_ab_mean:.6f}")
            print(f"    |pred(cond_a) - pred(zero_cond)| mean={pred_az_mean:.6f}")
            print(f"    pred(cond_a) std={pred_a_std:.6f}, pred(zero_cond) std={pred_z_std:.6f}")

            # 额外：检查 cond_adapter 是否把条件差异压没了（只在 cross-attn 模式有意义）
            if mode not in ["concat", "cat"]:
                try:
                    stable_unet = model_core.model if hasattr(model_core, "model") else None
                    if stable_unet is not None and getattr(stable_unet, "use_cross_attention", False):
                        if getattr(stable_unet, "use_cond_adapter", False) and getattr(stable_unet, "cond_norm", None) is not None:
                            za = z_cond_a
                            zb = z_cond_b
                            z0 = z_cond_zero
                            z_pre = (za - zb).abs().mean().item()
                            mode2 = str(getattr(stable_unet, "cond_adapter_mode", "residual")).lower()
                            strength = float(getattr(stable_unet, "cond_adapter_strength", 0.0))
                            da = stable_unet.cond_proj(stable_unet.cond_norm(za))
                            db = stable_unet.cond_proj(stable_unet.cond_norm(zb))
                            d0 = stable_unet.cond_proj(stable_unet.cond_norm(z0))

                            if mode2 == "replace":
                                za_used, zb_used, z0_used = da, db, d0
                            elif mode2 == "residual":
                                za_used = za + strength * da
                                zb_used = zb + strength * db
                                z0_used = z0 + strength * d0
                            else:
                                za_used, zb_used, z0_used = za, zb, z0

                            z_post = (za_used - zb_used).abs().mean().item()
                            z_post0 = (za_used - z0_used).abs().mean().item()
                            print(f"    |z_cond_a - z_cond_b| mean (pre-adapter)={z_pre:.6f}")
                            print(f"    |z_used(cond_a) - z_used(cond_b)| mean={z_post:.6f}")
                            print(f"    |z_used(cond_a) - z_used(zero_cond)| mean={z_post0:.6f}")
                except Exception as _:
                    pass
        except Exception as e:
            print(f"  ⚠️ cond-pred probe failed: {e}")

        # 采样（同一个 z_init，不同 x_cond）
        out_a = self.diffusion.sample(x_cond_a, z_init=z_init)
        out_b = self.diffusion.sample(x_cond_b, z_init=z_init)

        # 输出范围保护
        out_a = out_a.clamp(0.0, 1.0)
        out_b = out_b.clamp(0.0, 1.0)

        diff = (out_a - out_b).abs()
        diff_mean = diff.mean().item()
        diff_max = diff.max().item()

        # 也看一下 "输出更像 GT 还是更像彼此"
        # 尺寸对齐：裁剪到最小公共尺寸，避免尺寸不匹配错误
        h_a = min(out_a.shape[-2], x_gt_a.shape[-2])
        w_a = min(out_a.shape[-1], x_gt_a.shape[-1])
        h_b = min(out_b.shape[-2], x_gt_b.shape[-2])
        w_b = min(out_b.shape[-1], x_gt_b.shape[-1])
        
        out_a_aligned = out_a[:, :, :h_a, :w_a]
        x_gt_a_aligned = x_gt_a[:, :, :h_a, :w_a]
        out_b_aligned = out_b[:, :, :h_b, :w_b]
        x_gt_b_aligned = x_gt_b[:, :, :h_b, :w_b]
        
        da = (out_a_aligned - x_gt_a_aligned).abs().mean().item()
        db = (out_b_aligned - x_gt_b_aligned).abs().mean().item()

        print("=> Conditioning sensitivity test")
        print(f"  selected from pool_k={len(cond_list)} with max L1(x_cond)={best_d:.6f}")
        print(f"  cond_a id: {id_a}")
        print(f"  cond_b id: {id_b}")
        print(f"  |out_a - out_b| mean={diff_mean:.6f}, max={diff_max:.6f}")
        print(f"  |out_a - gt_a| mean={da:.6f}")
        print(f"  |out_b - gt_b| mean={db:.6f}")

        # 打印条件本身差异（像素空间 + latent 空间）
        cond_pix_mean = (x_cond_a - x_cond_b).abs().mean().item()
        cond_pix_max = (x_cond_a - x_cond_b).abs().max().item()
        print(f"  |x_cond_a - x_cond_b| mean={cond_pix_mean:.6f}, max={cond_pix_max:.6f}")
        # z_cond 差异（latent 或像素扩散空间的 [-1,1]）
        cond_lat_mean = (z_cond_a - z_cond_b).abs().mean().item()
        cond_lat_max = (z_cond_a - z_cond_b).abs().max().item()
        print(f"  |z_cond_a - z_cond_b| mean={cond_lat_mean:.6f}, max={cond_lat_max:.6f}")

        # 保存可视化（不做回原尺寸插值，避免插值本身洗掉纹理）
        utils.logging.save_image(x_cond_a.cpu(), os.path.join(save_root, "cond_a.png"), nrow=1)
        utils.logging.save_image(x_cond_b.cpu(), os.path.join(save_root, "cond_b.png"), nrow=1)
        utils.logging.save_image(x_gt_a.cpu(), os.path.join(save_root, "gt_a.png"), nrow=1)
        utils.logging.save_image(x_gt_b.cpu(), os.path.join(save_root, "gt_b.png"), nrow=1)
        utils.logging.save_image(out_a.cpu(), os.path.join(save_root, "out_a.png"), nrow=1)
        utils.logging.save_image(out_b.cpu(), os.path.join(save_root, "out_b.png"), nrow=1)

        # diff 图增强对比：按 max 归一化到 [0,1]
        diff_vis = diff / max(diff_max, 1e-8)
        utils.logging.save_image(diff_vis.cpu(), os.path.join(save_root, "diff_abs_norm.png"), nrow=1)

    def restore(self, val_loader, r=None):
        image_folder = self.config.data.test_save_dir
        with torch.no_grad():
            # 先做一次定位实验（可通过 config.sampling.condition_sensitivity_test 开关）
            self._conditioning_sensitivity_test(val_loader)

            for i, (x, y) in enumerate(val_loader):
                # y 可能是字符串列表，也可能是 dict 列表（包含文件名/尺寸/padding信息）
                print(f"=> starting processing batch {i}, batch_meta_type={type(y)}")
                x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
                x_cond = x[:, :3, :, :].to(self.diffusion.device)
                x_output = self.diffusive_restoration(x_cond, r=r)
                # 在latent空间模式下，sample_image已经返回[0,1]范围的图像
                # 在像素空间模式下，需要inverse_data_transform
                if not self.diffusion.use_latent:
                    x_output = inverse_data_transform(x_output)
                # 确保在[0,1]范围内
                x_output = torch.clamp(x_output, 0.0, 1.0)

                # 处理 batch 中的每张图像（避免拼接）
                batch_size = x_output.shape[0]
                meta_list = y if isinstance(y, (list, tuple)) else [y] * batch_size
                if len(meta_list) != batch_size:
                    # 极端情况下 meta 数量不匹配，做一个兜底（不影响推理主流程）
                    meta_list = (list(meta_list) + [meta_list[-1]] * batch_size)[:batch_size]

                # 兼容旧版 “img_id_...尺寸信息...” 的后缀（仅用于去掉 padding；不再插值回原图）
                import re
                legacy_size_pattern = r'_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$'

                for b in range(batch_size):
                    # 获取单张图像
                    x_output_single = x_output[b:b+1]  # 保持batch维度
                    meta = meta_list[b]

                    # ---- 1) 解析文件名（保证输出名与输入一致）----
                    if isinstance(meta, dict):
                        # 优先使用 input_filename 的 stem（最接近“输入文件名”）
                        in_fn = str(meta.get("input_filename", "")) if meta.get("input_filename", "") is not None else ""
                        if in_fn:
                            base_name = os.path.splitext(os.path.basename(in_fn))[0]
                            out_ext = os.path.splitext(os.path.basename(in_fn))[1] or ".png"
                        else:
                            base_name = str(meta.get("name", f"img_{i}_{b}"))
                            out_ext = ".png"
                    else:
                        base_name = str(meta)
                        out_ext = ".png"

                    # ---- 2) 裁回原尺寸（无插值）----
                    if isinstance(meta, dict):
                        orig_h = int(meta.get("orig_h", x_output_single.shape[2]))
                        orig_w = int(meta.get("orig_w", x_output_single.shape[3]))
                        pad_left = int(meta.get("pad_left", 0))
                        pad_top = int(meta.get("pad_top", 0))
                        x_output_final = x_output_single[:, :, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]
                    else:
                        # 兼容旧版：若有 “..._wd_orig_ht_orig_wd_new_ht_new_paste_x_paste_y_max_size”
                        m = re.search(legacy_size_pattern, str(meta))
                        if m:
                            wd_orig, ht_orig, wd_new, ht_new, paste_x, paste_y, _max_size = map(int, m.groups())
                            # 只能去掉 padding，无法恢复被 resize 丢失的原始细节（这里按你的要求，不做插值）
                            x_output_final = x_output_single[:, :, paste_y:paste_y + ht_new, paste_x:paste_x + wd_new]
                            base_name = re.sub(legacy_size_pattern, "", str(meta))
                            out_ext = ".png"
                        else:
                            x_output_final = x_output_single

                    # 额外保护：裁剪为空时兜底
                    if x_output_final.numel() == 0:
                        x_output_final = x_output_single

                    # 保存单张图像（使用 nrow=1 确保不拼接）
                    print(f"  => Image {b}: saving as {base_name}{out_ext} (no interpolation)")
                    save_path = os.path.join(image_folder, f"{base_name}{out_ext}")
                    utils.logging.save_image(x_output_final, save_path, nrow=1)

    def diffusive_restoration(self, x_cond, r=None):
        # Stage-1: latent diffusion restoration
        x_stage1 = self.diffusion.sample(x_cond, z_init=None)

        # Stage-2: pixel-domain refinement (optional)
        # 可选：如果在 sampling 中启用了 wavelet projection guidance，并且想避免重复 stage2 计算，
        # 可以在配置中设置 sampling.wavelet_guidance.skip_final_refiner=True
        wg_cfg = getattr(self.config.sampling, "wavelet_guidance", None)
        skip_final_refiner = bool(getattr(wg_cfg, "skip_final_refiner", False)) if wg_cfg is not None else False

        if self.refiner is not None and not skip_final_refiner:
            x_stage2 = self.refiner(x_cond.to(self.diffusion.device), x_stage1)
            return x_stage2

        return x_stage1

    def overlapping_grid_indices(self, x_cond, output_size, r=None):
        _, c, h, w = x_cond.shape
        # 使用配置中的grid_r值，如果没有传入r参数
        if r is None:
            r = getattr(self.config.data, 'grid_r', 16)
        h_list = [i for i in range(0, h - output_size + 1, r)]
        w_list = [i for i in range(0, w - output_size + 1, r)]
        return h_list, w_list
