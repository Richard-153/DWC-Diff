import argparse
import os
import torch
import torch.backends.cudnn as cudnn
import torch.utils.data
import numpy as np
import time
from dataset import Data
from models import DenoisingDiffusion
import utils.optimize
import utils.logging
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import itertools
import re
import math

from utils.config_utils import load_config
from utils.model_utils import unwrap_model, strip_module_prefix


def config_get():
    parser = argparse.ArgumentParser()
    # 参数配置文件路径
    parser.add_argument("--config", default='configs.yml', type=str, required=False, help="Path to the config file")
    args = parser.parse_args()
    return load_config(args.config)


def _psnr_torch(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    pred/target: [1,3,H,W] in [0,1]
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return float("inf")
    return float((-10.0 * torch.log10(mse)).item())


def _crop_to_original(x: torch.Tensor, meta):
    """
    x: [1,3,H,W]
    meta: dict or legacy str
    返回裁剪后的 x（不插值）
    """
    legacy_size_pattern = r'_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$'
    if isinstance(meta, dict):
        orig_h = int(meta.get("orig_h", x.shape[2]))
        orig_w = int(meta.get("orig_w", x.shape[3]))
        pad_left = int(meta.get("pad_left", 0))
        pad_top = int(meta.get("pad_top", 0))
        x2 = x[:, :, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]
        return x2 if x2.numel() > 0 else x

    m = re.search(legacy_size_pattern, str(meta))
    if m:
        _, _, wd_new, ht_new, paste_x, paste_y, _ = map(int, m.groups())
        x2 = x[:, :, paste_y:paste_y + ht_new, paste_x:paste_x + wd_new]
        return x2 if x2.numel() > 0 else x
    return x


@torch.no_grad()
def _run_validation(diffusion: DenoisingDiffusion, val_loader, step: int, config):
    """
    训练中轻量验证：
    - 采样少量图像
    - （可选）跑 stage2 refiner
    - 计算 PSNR
    - 保存 cond/gt/out
    """
    save_root = os.path.join(config.data.val_save_dir, f"step_{step}")
    os.makedirs(save_root, exist_ok=True)

    # 仅跑少量 batch，避免显著拖慢训练
    max_batches = int(getattr(getattr(config, "evaluation", None), "val_max_batches", 3) or 3)

    diffusion.model.eval()
    if getattr(diffusion, "refiner", None) is not None:
        diffusion.refiner.eval()
    if getattr(diffusion, "vae", None) is not None:
        diffusion.vae.eval()

    psnr_sum, psnr_cnt = 0.0, 0

    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break

        x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
        x = x.to(diffusion.device)
        x_cond = x[:, :3, :, :]
        x_gt = x[:, 3:, :, :].clamp(0.0, 1.0)

        # stage1 sample
        x_out = diffusion.sample(x_cond, z_init=None)
        if not diffusion.use_latent:
            # pixel diffusion outputs [-1,1]
            x_out = ((x_out + 1.0) / 2.0).clamp(0.0, 1.0)
        else:
            x_out = x_out.clamp(0.0, 1.0)

        # optional stage2 refiner
        if getattr(diffusion, "refiner", None) is not None:
            x_out = diffusion.refiner(x_cond, x_out).clamp(0.0, 1.0)

        batch_size = x_out.shape[0]
        meta_list = y if isinstance(y, (list, tuple)) else [y] * batch_size
        if len(meta_list) != batch_size:
            meta_list = (list(meta_list) + [meta_list[-1]] * batch_size)[:batch_size]

        for b in range(batch_size):
            out_1 = _crop_to_original(x_out[b:b + 1], meta_list[b])
            gt_1 = _crop_to_original(x_gt[b:b + 1], meta_list[b])
            if out_1.shape[-2:] != gt_1.shape[-2:]:
                h = min(out_1.shape[-2], gt_1.shape[-2])
                w = min(out_1.shape[-1], gt_1.shape[-1])
                out_1 = out_1[:, :, :h, :w]
                gt_1 = gt_1[:, :, :h, :w]

            psnr_val = _psnr_torch(out_1, gt_1)
            psnr_sum += psnr_val
            psnr_cnt += 1

            # 保存少量图像（每个 step 前几张）
            if psnr_cnt <= 8:
                utils.logging.save_image(x_cond[b:b + 1].cpu(), os.path.join(save_root, f"b{i}_{b}_cond.png"), nrow=1)
                utils.logging.save_image(gt_1.cpu(), os.path.join(save_root, f"b{i}_{b}_gt.png"), nrow=1)
                utils.logging.save_image(out_1.cpu(), os.path.join(save_root, f"b{i}_{b}_out.png"), nrow=1)

    avg_psnr = psnr_sum / max(psnr_cnt, 1)
    print(f"=> validation@step {step}: PSNR={avg_psnr:.4f} dB over {psnr_cnt} images (saved to {save_root})")
    return avg_psnr


def main():
    config = config_get()

    # 判断是否使用 cuda
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print("=> using device: {}".format(device))
    config.device = device

    # 随机种子
    torch.manual_seed(config.training.seed)
    np.random.seed(config.training.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.training.seed)
    torch.backends.cudnn.benchmark = True

    # 加载数据
    DATASET = Data(config)
    # 使用整图训练（parse_patches=False）和测试集作为验证集（use_test_as_val=True）
    train_loader, val_loader = DATASET.get_loaders(parse_patches=False, use_test_as_val=True)
    
    print(f"\n=> Data loading:")
    print(f"  Train set: {config.data.train_data_dir}")
    print(f"  Validation set (test set): {config.data.test_data_dir}")

    # 创建模型
    print("=> creating denoising diffusion model")
    diffusion = DenoisingDiffusion(config)
    diffusion.to(device)
    
    # 优化器（UNet + 可选 Refiner；VAE保持冻结）
    # 注意：VAE已经在初始化时设置为eval模式，不需要优化
    params = list(diffusion.model.parameters())
    if getattr(diffusion, "refiner", None) is not None:
        params = list(itertools.chain(params, diffusion.refiner.parameters()))
        print("=> Optimizer includes Refiner parameters (joint training)")
    optimizer = utils.optimize.get_optimizer(config, params)
    
    # 学习率调度器（按epoch调度，不是按batch）
    # 对于扩散模型，通常使用constant或很慢的衰减
    # 如果需要衰减，建议使用CosineAnnealingLR或ReduceLROnPlateau
    # 这里使用constant learning rate（不衰减）
    scheduler = None  # 暂时不使用学习率调度器，保持constant lr
    
    start_epoch = 0
    step = 0
    resume_path = config.training.resume if hasattr(config.training, 'resume') else None
    
    # 损失平滑（移动平均）
    loss_history = []
    loss_window_size = 100  # 使用最近100步的平均损失
    
    # 加载检查点（支持resume）
    if resume_path and os.path.isfile(resume_path + '.pth.tar'):
        print(f"=> loading checkpoint from {resume_path}.pth.tar")
        checkpoint = utils.logging.load_checkpoint(resume_path + '.pth.tar', device)
        
        # 恢复训练状态
        start_epoch = checkpoint.get('epoch', 0)
        step = checkpoint.get('step', 0)
        
        # 恢复模型权重
        state_dict = checkpoint.get('state_dict', checkpoint.get('model', None))
        if state_dict is not None:
            state_dict = strip_module_prefix(state_dict)
            
            try:
                unwrap_model(diffusion.model).load_state_dict(state_dict, strict=True)
                print(f"  ✓ Model weights loaded")
            except Exception as e:
                # 训练脚本这里不要静默继续：架构不匹配会导致你“以为在 resume”，实际从随机初始化开始训
                print(f"  ❌ Error: Failed to load model weights: {e}")
                raise

        # 恢复 Refiner 权重（如果 checkpoint 里有）
        ref_state = checkpoint.get("refiner_state_dict", None)
        if ref_state is not None and getattr(diffusion, "refiner", None) is not None:
            try:
                ref_state = strip_module_prefix(ref_state)
                unwrap_model(diffusion.refiner).load_state_dict(ref_state, strict=True)
                print("  ✓ Refiner weights loaded")
            except Exception as e:
                print(f"  ❌ Error: Failed to load refiner weights: {e}")
                raise
        
        # 恢复 EMA 模型权重（如果存在且启用EMA）
        if hasattr(diffusion, 'use_ema') and diffusion.use_ema and diffusion.model_ema is not None:
            ema_state_dict = checkpoint.get('ema_state_dict', None)
            if ema_state_dict is not None:
                ema_state_dict = strip_module_prefix(ema_state_dict)
                
                try:
                    unwrap_model(diffusion.model_ema).load_state_dict(ema_state_dict, strict=True)
                    print(f"  ✓ EMA model weights loaded")
                except Exception as e:
                    print(f"  ⚠ Warning: Failed to load EMA model weights: {e}")
                    # 如果没有保存的EMA权重，用原模型权重初始化EMA
                    diffusion.model_ema.load_state_dict(diffusion.model.state_dict())
                    print(f"  ⚠ Warning: Initialized EMA from model weights")
            else:
                # 如果没有保存的EMA权重，用原模型权重初始化EMA
                diffusion.model_ema.load_state_dict(diffusion.model.state_dict())
                print(f"  ⚠ Warning: No EMA weights found, initialized EMA from model weights")
        
        # 恢复优化器状态
        if 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
                print(f"  ✓ Optimizer state loaded")
            except Exception as e:
                print(f"  ⚠ Warning: Failed to load optimizer state: {e}")
        
        # 恢复学习率调度器状态
        if 'scheduler' in checkpoint and scheduler is not None:
            try:
                scheduler.load_state_dict(checkpoint['scheduler'])
                print(f"  ✓ Scheduler state loaded")
            except Exception as e:
                print(f"  ⚠ Warning: Failed to load scheduler state: {e}")
        
        print(f"=> Resumed from checkpoint: epoch {start_epoch}, step {step}")
    
    # 训练循环
    cudnn.benchmark = True
    print("=> starting diffusion model training")
    
    for epoch in range(start_epoch, config.training.n_epochs):
        print(f'=> current epoch: {epoch}')
        data_start = time.time()
        data_time = 0
        
        diffusion.model.train()  # 设置UNet为训练模式
        # VAE仅在use_latent=True时存在
        if getattr(diffusion, "vae", None) is not None:
            diffusion.vae.eval()      # VAE保持评估模式（冻结）
        
        for i, (x, y) in enumerate(train_loader):
            # x的形状应该是 [B, 6, H, W] 或 [B, T, 6, H, W]
            # 前3个通道是条件图像，后3个通道是目标图像
            if x.ndim == 5:
                x = x.flatten(0, 1)  # [B*T, 6, H, W]
            
            n = x.size(0)
            data_time += time.time() - data_start
            step += 1
            
            x = x.to(device)
            
            # 前向传播和计算损失
            optimizer.zero_grad()
            # 前100步添加调试信息
            debug = (step <= 100 and step % 10 == 0)
            loss = diffusion.compute_loss(x, debug=debug)
            
            # 检查NaN/Inf
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  ⚠️ Warning: Loss is NaN or Inf at step {step}, skipping batch")
                data_start = time.time()
                continue
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪：稳定训练，防止梯度爆炸
            # ✅ 注意：optimizer 里包含 UNet + (可选) Refiner 参数，因此裁剪也必须覆盖全部可训练参数
            # 从配置中读取最大梯度范数（SD 官方实现使用 1.0）
            max_grad_norm = getattr(config.training, 'grad_clip_norm', 1.0)
            params_to_clip = []
            for g in optimizer.param_groups:
                params_to_clip.extend(g.get("params", []))
            grad_norm = torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=max_grad_norm)
            
            # 检查梯度是否异常
            # grad_norm 可能是 float 或 0-d tensor；避免 torch.tensor(tensor) 触发告警
            if not math.isfinite(float(grad_norm)):
                print(f"  ⚠️ Warning: Gradient norm is NaN or Inf at step {step}, skipping update")
                optimizer.zero_grad()  # 清除梯度
                data_start = time.time()
                continue
            
            # 如果梯度被裁剪，打印警告（每1000步）
            if grad_norm > max_grad_norm and step % 1000 == 0:
                print(f"  ⚠️ Warning: Gradient clipped at step {step}: {grad_norm:.4f} > {max_grad_norm:.4f}")
            
            # 调试信息：打印梯度范数（前100步或每1000步）
            if step <= 100 and step % 10 == 0:
                print(f"  DEBUG step {step}: grad_norm={grad_norm:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}")
            elif step % 1000 == 0:
                print(f"  INFO step {step}: grad_norm={grad_norm:.4f}, lr={optimizer.param_groups[0]['lr']:.6f}")
            
            optimizer.step()
            
            # 更新 EMA 模型（每一步都更新）
            if hasattr(diffusion, 'use_ema') and diffusion.use_ema:
                diffusion.update_ema()
            
            # 学习率调度器（如果使用）应该在epoch结束时调用，而不是每个batch
            # if scheduler is not None:
            #     scheduler.step()  # 移到epoch循环外
            data_start = time.time()
            
            # 更新损失历史
            loss_history.append(loss.item())
            if len(loss_history) > loss_window_size:
                loss_history.pop(0)
            avg_loss = sum(loss_history) / len(loss_history)
            
            # 打印训练信息（包含移动平均损失 + 损失拆分）
            if step % 10 == 0:
                extra = ""
                if hasattr(diffusion, 'last_loss_dict') and diffusion.last_loss_dict:
                    d = diffusion.last_loss_dict
                    parts = []
                    if "mse" in d:
                        parts.append(f"MSE={d.get('mse', 0):.6f}")
                    if "l1" in d and d.get('l1_weight', 0) > 0:
                        parts.append(f"L1={d.get('l1', 0):.6f}(w={d.get('l1_weight', 0):.2f})")
                    if "ref_total" in d:
                        w_ref = float(d.get("ref_weight", 0.0))
                        w_l1 = float(d.get("ref_l1_weight", 0.0))
                        w_grad = float(d.get("ref_grad_weight", 0.0))
                        w_whf = float(d.get("ref_wavelet_hf_weight", 0.0))
                        parts.append(f"Ref_w={w_ref:g}(l1={w_l1:g},grad={w_grad:g},whf={w_whf:g})")
                        parts.append(f"Ref_total={d.get('ref_total', 0):.6f}")
                        parts.append(f"Ref_l1={d.get('ref_l1', 0):.6f}")
                        parts.append(f"Ref_grad={d.get('ref_grad', 0):.6f}")
                        if w_whf > 0:
                            parts.append(f"Ref_whf={d.get('ref_wavelet_hf', 0):.6f}")
                    # total（用 loss.item() 也行，这里优先用 loss_dict.total）
                    if "total" in d:
                        parts.append(f"Total={d.get('total', 0):.6f}")
                    if parts:
                        extra = " | " + " ".join(parts)

                print(
                    f"step: {step}, loss: {loss.item():.6f}, avg_loss: {avg_loss:.6f}, time: {data_time / (i+1):.6f}"
                    + extra
                )
            
            # 验证
            if step % config.training.validation_freq == 0:
                # 验证时使用 EMA 模型（如果启用）
                if hasattr(diffusion, 'use_ema') and diffusion.use_ema and diffusion.model_ema is not None:
                    # EMA 模型已经在 eval 模式，不需要切换
                    print(f"=> validation at step {step} (using EMA model)")
                else:
                    diffusion.model.eval()
                    print(f"=> validation at step {step} (using regular model)")

                _run_validation(diffusion, val_loader, step, config)
                
                # 恢复训练模式（只对原模型，EMA模型保持eval）
                diffusion.model.train()
            
            # 保存检查点
            if step % config.training.snapshot_freq == 0 or step == 1:
                save_path = config.training.resume if hasattr(config.training, 'resume') else './model'
                # 处理DataParallel：保存时移除module前缀
                state_dict_to_save = diffusion.model.module.state_dict() if hasattr(diffusion.model, 'module') else diffusion.model.state_dict()
                
                # 保存 EMA 模型权重（如果启用）
                checkpoint_dict = {
                    'epoch': epoch + 1,
                    'step': step,
                    'state_dict': state_dict_to_save,
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler is not None else None,
                    'config': config,
                }
                # 保存 Refiner（如果启用）
                if getattr(diffusion, "refiner", None) is not None:
                    ref_state_to_save = diffusion.refiner.module.state_dict() if hasattr(diffusion.refiner, "module") else diffusion.refiner.state_dict()
                    checkpoint_dict["refiner_state_dict"] = ref_state_to_save
                
                if hasattr(diffusion, 'use_ema') and diffusion.use_ema and diffusion.model_ema is not None:
                    ema_state_dict_to_save = diffusion.model_ema.module.state_dict() if hasattr(diffusion.model_ema, 'module') else diffusion.model_ema.state_dict()
                    checkpoint_dict['ema_state_dict'] = ema_state_dict_to_save
                
                utils.logging.save_checkpoint(checkpoint_dict, filename=save_path)
                print(f"=> saved checkpoint at step {step} (epoch {epoch + 1})" + 
                      (f" [with EMA]" if hasattr(diffusion, 'use_ema') and diffusion.use_ema else ""))
            
            # 检查是否达到最大迭代次数
            if step >= config.training.n_iters:
                print(f"=> reached maximum iterations {config.training.n_iters}, stopping training")
                break
        
        if step >= config.training.n_iters:
            break
    
    print("=> training completed")


if __name__ == "__main__":
    main()
