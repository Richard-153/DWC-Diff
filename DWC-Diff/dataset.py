import os
import torch
import numpy as np
import torchvision
import torch.utils.data
import PIL
import re
import random
import math
import torch.nn.functional as F


class Data:
    def __init__(self, config):
        self.config = config
        self.transforms = torchvision.transforms.Compose([torchvision.transforms.ToTensor()])

    def get_loaders(self, parse_patches=True, use_test_as_val=True):
        """
        获取训练和验证数据加载器
        
        Args:
            parse_patches: 是否使用patches
            use_test_as_val: 是否使用测试集作为验证集（默认True，这是正确的做法）
                            False时使用独立的验证集（如果配置了val_data_dir）
        """
        train_path = os.path.join(self.config.data.train_data_dir)
        
        # 优先使用独立的验证集（如果配置了），否则使用测试集作为验证集
        if hasattr(self.config.data, 'val_data_dir') and self.config.data.val_data_dir and not use_test_as_val:
            val_path = os.path.join(self.config.data.val_data_dir)
            print(f"  Using independent validation set: {val_path}")
        else:
            # 使用测试集作为验证集（这是标准的做法）
            val_path = os.path.join(self.config.data.test_data_dir)
            print(f"  Using test set as validation set: {val_path}")

        # patch_size和patch_n只在parse_patches=True时使用，如果使用整图训练可以传入任意值（不会被使用）
        patch_size = getattr(self.config.data, 'image_size', 64) if parse_patches else 64
        # 使用getattr安全获取patch_n，如果不存在则使用默认值16（整图训练时不会被使用）
        patch_n = getattr(self.config.training, 'patch_n', 16)
        train_dataset = MyDataset(train_path,
                                  n=patch_n,
                                  patch_size=patch_size,
                                  transforms=self.transforms,
                                  parse_patches=parse_patches,
                                  config=self.config)
        val_dataset = MyDataset(val_path,
                                n=patch_n,
                                patch_size=patch_size,
                                transforms=self.transforms,
                                parse_patches=parse_patches,
                                config=self.config)

        # 整图训练时的batch_size处理
        if not parse_patches:
            # 如果用户没有显式设置整图训练的batch_size，默认使用1（避免显存溢出）
            # 但允许用户通过配置文件覆盖这个值
            original_batch_size = self.config.training.batch_size
            if original_batch_size > 1:
                print(f"  ⚠️  Warning: Using whole-image training with batch_size={original_batch_size}")
                print(f"     Make sure you have enough GPU memory! If OOM occurs, set batch_size=1")
            # 不再强制设置为1，使用配置文件中的值
            # 如果用户想限制batch_size，可以在配置文件中设置较小的值
        else:
            # patches训练时，batch_size可以正常使用
            pass

        # 自定义collate函数，确保img_id正确处理
        def custom_collate_fn(batch):
            """
            自定义 collate：
            - patch 模式下：直接 stack（尺寸固定）
            - 整图模式下：允许每张图像尺寸不同，batch 内动态 padding 到同一尺寸再 stack
              并对齐到 (VAE/UNet) 所需的倍数，避免 shape 不兼容。
            """
            images = [item[0] for item in batch]
            metas = [item[1] for item in batch]

            # 1) 如果尺寸一致，直接 stack（兼容 parse_patches=True 的 [T,6,H,W] 或整图已同尺寸）
            shapes = [tuple(img.shape) for img in images]
            if len(set(shapes)) == 1:
                return torch.stack(images, dim=0), metas

            # 2) 尺寸不一致：仅支持整图模式（每项应为 [C,H,W]）
            if any(img.ndim != 3 for img in images):
                raise ValueError(
                    "Found variable shapes in batch, but some samples are not 3D tensors [C,H,W]. "
                    f"Shapes={shapes}"
                )

            # ---- 计算需要对齐的倍数 ----
            # latent 模式下，VAE 编解码通常要求 H/W 为 8 的倍数（SD VAE downsample factor=8）
            use_latent = bool(getattr(self.config, "use_latent", True))
            vae_factor = 8 if use_latent else 1

            # UNet 下采样层数 = len(ch_mult)-1，对齐到 2^(levels-1)
            ch_mult = getattr(self.config.model, "ch_mult", [1, 2, 4, 8])
            levels = len(list(ch_mult)) if ch_mult is not None else 4
            unet_factor = 2 ** max(levels - 1, 0)

            # lcm(vae_factor, unet_factor)
            def _lcm(a, b):
                return abs(a * b) // math.gcd(a, b) if a and b else max(a, b)

            pad_multiple = int(getattr(self.config.data, "pad_to_multiple", _lcm(vae_factor, unet_factor)))
            pad_multiple = max(1, pad_multiple)

            # ---- 计算 batch 目标尺寸（动态）----
            hs = [int(img.shape[-2]) for img in images]
            ws = [int(img.shape[-1]) for img in images]
            max_h = max(hs)
            max_w = max(ws)

            # 向上取整到 pad_multiple 的倍数
            target_h = int(math.ceil(max_h / pad_multiple) * pad_multiple)
            target_w = int(math.ceil(max_w / pad_multiple) * pad_multiple)

            padded = []
            padded_metas = []
            for img, meta in zip(images, metas):
                c, h, w = img.shape
                pad_left = (target_w - w) // 2
                pad_right = target_w - w - pad_left
                pad_top = (target_h - h) // 2
                pad_bottom = target_h - h - pad_top

                img_pad = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)
                padded.append(img_pad)

                # meta 统一成 dict，便于后续推理/保存时裁回原尺寸、保持文件名一致
                if isinstance(meta, dict):
                    meta2 = dict(meta)
                else:
                    meta2 = {"name": str(meta)}

                # 记录原始尺寸与 padding 信息（用于恢复原尺寸时直接裁剪，无插值）
                meta2.setdefault("orig_h", h)
                meta2.setdefault("orig_w", w)
                meta2["pad_left"] = int(pad_left)
                meta2["pad_top"] = int(pad_top)
                meta2["padded_h"] = int(target_h)
                meta2["padded_w"] = int(target_w)
                meta2["pad_multiple"] = int(pad_multiple)
                padded_metas.append(meta2)

            return torch.stack(padded, dim=0), padded_metas
        
        # 训练数据
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.config.training.batch_size,
                                                   shuffle=True, num_workers=self.config.data.num_workers,
                                                   pin_memory=True, collate_fn=custom_collate_fn)
        # 评估数据
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=self.config.sampling.batch_size,
                                                 shuffle=False, num_workers=self.config.data.num_workers,
                                                 pin_memory=True, collate_fn=custom_collate_fn)
        
        # 打印实际使用的batch_size
        print(f"  => Actual training batch_size: {self.config.training.batch_size}")
        print(f"  => Actual validation batch_size: {self.config.sampling.batch_size}")

        return train_loader, val_loader


# 数据集加载类
class MyDataset(torch.utils.data.Dataset):
    def __init__(self, dir, patch_size, n, transforms, parse_patches=True, config=None):
        super().__init__()

        self.dir = dir
        input_dir = os.path.join(dir, 'input')
        target_dir = os.path.join(dir, 'target')
        input_names_raw = os.listdir(input_dir)
        gt_names_raw = os.listdir(target_dir)

        # =========================================================
        # ✅ 关键修复：严格按文件名 stem 配对 input/target
        #
        # 原逻辑是用 os.listdir 的顺序直接 index 配对，这在 Windows/不同文件系统
        # 下很容易顺序不同导致“条件和GT错配”，表现为 loss 难下降、输出图像不提升。
        # =========================================================
        def _stem(fn: str) -> str:
            return os.path.splitext(os.path.basename(fn))[0]

        input_map = {}
        for fn in input_names_raw:
            s = _stem(fn)
            # 若存在重名 stem，保留第一个并提示（避免 silent override）
            if s in input_map:
                print(f"  ⚠️  Warning: duplicate input stem '{s}': '{input_map[s]}' vs '{fn}' (keeping first)")
                continue
            input_map[s] = fn

        target_map = {}
        for fn in gt_names_raw:
            s = _stem(fn)
            if s in target_map:
                print(f"  ⚠️  Warning: duplicate target stem '{s}': '{target_map[s]}' vs '{fn}' (keeping first)")
                continue
            target_map[s] = fn

        input_stems = set(input_map.keys())
        target_stems = set(target_map.keys())
        common_stems = sorted(input_stems & target_stems)

        missing_in_target = sorted(input_stems - target_stems)
        missing_in_input = sorted(target_stems - input_stems)

        if len(common_stems) == 0:
            raise RuntimeError(
                f"No paired samples found under:\n"
                f"  input:  {input_dir}\n"
                f"  target: {target_dir}\n"
                f"Make sure filenames match by stem (e.g. input/xxx.png <-> target/xxx.png)."
            )

        # 如果有缺失，直接报错（防止你不知情地训练在错配/缺数据上）
        if missing_in_target or missing_in_input:
            msg_lines = [
                "Dataset pairing check failed (input/target mismatch by filename stem).",
                f"  input dir : {input_dir}",
                f"  target dir: {target_dir}",
                f"  input files : {len(input_names_raw)} (unique stems: {len(input_stems)})",
                f"  target files: {len(gt_names_raw)} (unique stems: {len(target_stems)})",
                f"  paired      : {len(common_stems)}",
            ]
            if missing_in_target:
                show = ", ".join(missing_in_target[:20])
                msg_lines.append(f"  missing in target ({len(missing_in_target)}): {show}" + (" ..." if len(missing_in_target) > 20 else ""))
            if missing_in_input:
                show = ", ".join(missing_in_input[:20])
                msg_lines.append(f"  missing in input  ({len(missing_in_input)}): {show}" + (" ..." if len(missing_in_input) > 20 else ""))
            raise RuntimeError("\n".join(msg_lines))

        # 形成严格对齐的列表（保证 __getitem__ 的 index 语义正确）
        self.input_names = [input_map[s] for s in common_stems]
        self.gt_names = [target_map[s] for s in common_stems]

        # 打印少量样本对，方便肉眼确认
        preview_k = 5
        print(f"=> Dataset paired by stem: {len(common_stems)} samples")
        for k in range(min(preview_k, len(common_stems))):
            s = common_stems[k]
            print(f"  pair[{k}]: stem='{s}' | input='{self.input_names[k]}' | target='{self.gt_names[k]}'")

        self.patch_size = patch_size
        self.transforms = transforms
        self.n = n
        self.parse_patches = parse_patches
        self.config = config  # 保存config引用

    @staticmethod
    def get_params(img, output_size, n):
        w, h = img.size
        th, tw = output_size
        if w == tw and h == th:
            return 0, 0, h, w

        i_list = [random.randint(0, h - th) for _ in range(n)]
        j_list = [random.randint(0, w - tw) for _ in range(n)]
        return i_list, j_list, th, tw

    @staticmethod
    def n_random_crops(img, x, y, h, w):
        crops = []
        for i in range(len(x)):
            new_crop = img.crop((y[i], x[i], y[i] + w, x[i] + h))
            crops.append(new_crop)
        return tuple(crops)

    def get_images(self, index):
        input_name = self.input_names[index]
        gt_name = self.gt_names[index]
        # 统一用 stem 作为 id（保证 Windows 路径/扩展名兼容）
        img_stem = os.path.splitext(os.path.basename(input_name))[0]
        input_img = PIL.Image.open(os.path.join(self.dir, 'input', input_name)) if self.dir else PIL.Image.open(input_name)
        try:
            gt_img = PIL.Image.open(os.path.join(self.dir, 'target', gt_name)) if self.dir else PIL.Image.open(gt_name)
        except:
            gt_img = PIL.Image.open(os.path.join(self.dir, 'target', gt_name)).convert('RGB') if self.dir else \
                PIL.Image.open(gt_name).convert('RGB')

        if self.parse_patches:
            i, j, h, w = self.get_params(input_img, (self.patch_size, self.patch_size), self.n)
            input_img = self.n_random_crops(input_img, i, j, h, w)
            gt_img = self.n_random_crops(gt_img, i, j, h, w)
            outputs = [torch.cat([self.transforms(input_img[i]), self.transforms(gt_img[i])], dim=0)
                       for i in range(self.n)]
            return torch.stack(outputs, dim=0), img_stem
        else:
            # 整图训练：不做 resize（支持任意尺寸）
            # batch 内对齐尺寸由 DataLoader 的 collate_fn 动态 padding 处理
            input_img = input_img.convert("RGB")
            gt_img = gt_img.convert("RGB")
            wd_orig, ht_orig = input_img.size

            x_in = self.transforms(input_img)   # [3,H,W] in [0,1]
            x_gt = self.transforms(gt_img)      # [3,H,W] in [0,1]

            if x_in.shape[-2:] != x_gt.shape[-2:]:
                raise ValueError(
                    f"Input/GT size mismatch for {input_name} vs {gt_name}: "
                    f"{tuple(x_in.shape[-2:])} vs {tuple(x_gt.shape[-2:])}"
                )

            meta = {
                "name": img_stem,               # 用于保存输出文件名
                "input_filename": str(input_name),
                "gt_filename": str(gt_name),
                "orig_h": int(ht_orig),
                "orig_w": int(wd_orig),
            }
            return torch.cat([x_in, x_gt], dim=0), meta

    def __getitem__(self, index):
        res = self.get_images(index)
        return res

    def __len__(self):
        return len(self.input_names)
