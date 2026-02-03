import argparse
import os
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import re
import utils
from dataset import Data
from models import DenoisingDiffusion, DiffusiveRestoration
from utils.config_utils import load_config


def config_get():
    parser = argparse.ArgumentParser()
    # 参数配置文件路径
    parser.add_argument("--config", default='configs.yml', type=str, required=False, help="Path to the config file")
    args = parser.parse_args()
    return load_config(args.config)


def _psnr_torch(pred: torch.Tensor, target: torch.Tensor, y_channel: bool = False) -> float:
    """
    pred/target: [1,3,H,W] in [0,1]
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if y_channel:
        # RGB -> Y (BT.601)
        r1, g1, b1 = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]
        r2, g2, b2 = target[:, 0:1], target[:, 1:2], target[:, 2:3]
        pred = 0.299 * r1 + 0.587 * g1 + 0.114 * b1
        target = 0.299 * r2 + 0.587 * g2 + 0.114 * b2

    mse = torch.mean((pred - target) ** 2)
    if mse.item() == 0:
        return float("inf")
    psnr = -10.0 * torch.log10(mse)
    return float(psnr.item())


def _crop_to_original(x: torch.Tensor, meta):
    """
    x: [1,3,H,W]
    meta: dict or str (legacy)
    返回裁剪后的 x（不插值）
    """
    # 兼容旧版 “..._wd_orig_ht_orig_wd_new_ht_new_paste_x_paste_y_max_size” 的后缀
    legacy_size_pattern = r'_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$'

    if isinstance(meta, dict):
        orig_h = int(meta.get("orig_h", x.shape[2]))
        orig_w = int(meta.get("orig_w", x.shape[3]))
        pad_left = int(meta.get("pad_left", 0))
        pad_top = int(meta.get("pad_top", 0))
        x = x[:, :, pad_top:pad_top + orig_h, pad_left:pad_left + orig_w]
        if x.numel() == 0:
            return x
        return x

    m = re.search(legacy_size_pattern, str(meta))
    if m:
        wd_orig, ht_orig, wd_new, ht_new, paste_x, paste_y, _max_size = map(int, m.groups())
        x2 = x[:, :, paste_y:paste_y + ht_new, paste_x:paste_x + wd_new]
        return x2 if x2.numel() > 0 else x

    return x


def _resolve_output_name(meta, i: int, b: int):
    """
    返回 (base_name, out_ext)
    """
    legacy_size_pattern = r'_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d+)$'

    if isinstance(meta, dict):
        in_fn = str(meta.get("input_filename", "")) if meta.get("input_filename", "") is not None else ""
        if in_fn:
            base_name = os.path.splitext(os.path.basename(in_fn))[0]
            out_ext = os.path.splitext(os.path.basename(in_fn))[1] or ".png"
        else:
            base_name = str(meta.get("name", f"img_{i}_{b}"))
            out_ext = ".png"
        return base_name, out_ext

    base_name = str(meta)
    m = re.search(legacy_size_pattern, base_name)
    if m:
        base_name = re.sub(legacy_size_pattern, "", base_name)
    return base_name, ".png"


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
    _, val_loader = DATASET.get_loaders(parse_patches=False)

    # 创建模型
    print("=> creating diffusion model")
    diffusion = DenoisingDiffusion(config)
    model = DiffusiveRestoration(diffusion, config)

    # =========================================================
    # Evaluation settings
    # =========================================================
    eval_cfg = getattr(config, "evaluation", None)
    compute_psnr = bool(getattr(eval_cfg, "compute_psnr", False)) if eval_cfg is not None else False
    psnr_y_channel = bool(getattr(eval_cfg, "psnr_y_channel", False)) if eval_cfg is not None else False
    psnr_print_per_image = bool(getattr(eval_cfg, "psnr_print_per_image", False)) if eval_cfg is not None else False

    # =========================================================
    # Restore + (optional) PSNR
    # =========================================================
    # ✅ 先运行 conditioning sensitivity test（如果启用）
    # 这个测试应该在计算 PSNR 之前运行
    if getattr(config.sampling, 'condition_sensitivity_test', False):
        print("\n" + "="*60)
        print("Running conditioning sensitivity test...")
        print("="*60)
        model._conditioning_sensitivity_test(val_loader)
        print("="*60 + "\n")
    
    if not compute_psnr:
        model.restore(val_loader, r=config.data.grid_r)
        return

    image_folder = config.data.test_save_dir
    os.makedirs(image_folder, exist_ok=True)

    psnr_sum = 0.0
    psnr_cnt = 0

    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            x = x.flatten(start_dim=0, end_dim=1) if x.ndim == 5 else x
            x = x.to(diffusion.device)

            x_cond = x[:, :3, :, :]
            x_gt = x[:, 3:, :, :]

            x_out = model.diffusive_restoration(x_cond, r=config.data.grid_r)
            if not diffusion.use_latent:
                # 像素扩散返回 [-1,1]
                from models.restoration import inverse_data_transform
                x_out = inverse_data_transform(x_out)
            x_out = torch.clamp(x_out, 0.0, 1.0)
            x_gt = torch.clamp(x_gt, 0.0, 1.0)

            batch_size = x_out.shape[0]
            meta_list = y if isinstance(y, (list, tuple)) else [y] * batch_size
            if len(meta_list) != batch_size:
                meta_list = (list(meta_list) + [meta_list[-1]] * batch_size)[:batch_size]

            for b in range(batch_size):
                out_1 = x_out[b:b + 1]
                gt_1 = x_gt[b:b + 1]
                meta = meta_list[b]

                out_1c = _crop_to_original(out_1, meta)
                gt_1c = _crop_to_original(gt_1, meta)
                if out_1c.numel() == 0 or gt_1c.numel() == 0:
                    out_1c, gt_1c = out_1, gt_1

                # 尺寸对齐（极端情况下 meta 不一致导致尺寸差）
                if out_1c.shape[-2:] != gt_1c.shape[-2:]:
                    h = min(out_1c.shape[-2], gt_1c.shape[-2])
                    w = min(out_1c.shape[-1], gt_1c.shape[-1])
                    out_1c = out_1c[:, :, :h, :w]
                    gt_1c = gt_1c[:, :, :h, :w]

                psnr_val = _psnr_torch(out_1c, gt_1c, y_channel=psnr_y_channel)
                psnr_sum += psnr_val
                psnr_cnt += 1

                if psnr_print_per_image:
                    base_name, _ = _resolve_output_name(meta, i, b)
                    print(f"[PSNR] {base_name}: {psnr_val:.4f} dB")

                base_name, out_ext = _resolve_output_name(meta, i, b)
                save_path = os.path.join(image_folder, f"{base_name}{out_ext}")
                utils.logging.save_image(out_1c.cpu(), save_path, nrow=1)

    avg_psnr = psnr_sum / max(psnr_cnt, 1)
    print(f"=> PSNR ({'Y' if psnr_y_channel else 'RGB'}): {avg_psnr:.4f} dB over {psnr_cnt} images")


if __name__ == '__main__':
    main()
