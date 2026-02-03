import torch
import os
import torchvision.utils as tvu


def save_image(img, file_directory, nrow=1):
    """
    保存图像
    
    Args:
        img: 图像tensor，形状为 [B, C, H, W] 或 [C, H, W]
        file_directory: 保存路径
        nrow: 每行显示的图像数量，默认为1（不拼接）
    """
    if not os.path.exists(os.path.dirname(file_directory)):
        os.makedirs(os.path.dirname(file_directory))
    # 如果输入是3维，添加batch维度
    if img.dim() == 3:
        img = img.unsqueeze(0)
    tvu.save_image(img, file_directory, nrow=nrow)


def save_checkpoint(state, filename):
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename))
    torch.save(state, filename + '.pth.tar')


def load_checkpoint(path, device):
    if device is None:
        return torch.load(path)
    else:
        return torch.load(path, map_location=device)
