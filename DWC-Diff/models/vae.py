import os

import torch
import torch.nn as nn

# ============================================================
# SD Official VAE only
# - 项目主线使用 diffusers 的 AutoencoderKL (stabilityai/sd-vae-*)
# - 你已明确不使用自定义 VAE：因此这里删除自定义 Encoder/Decoder/VAE 实现，减少维护与误用风险
# ============================================================

try:
    from diffusers import AutoencoderKL
    DIFFUSERS_AVAILABLE = True
except ImportError:
    DIFFUSERS_AVAILABLE = False
    print("Warning: diffusers library not available. SD official VAE will not work.")
    print("Please install it with: pip install diffusers")


class SDOfficialVAE(nn.Module):
    """SD官方VAE的包装类，兼容现有VAE接口"""
    def __init__(self, config):
        super().__init__()
        if not DIFFUSERS_AVAILABLE:
            raise ImportError("diffusers library is required for SD official VAE. Install with: pip install diffusers")
        
        self.config = config
        vae_config = config.vae
        
        # 获取SD官方VAE的路径或模型标识
        # 支持本地路径或HuggingFace模型ID
        vae_path = getattr(vae_config, 'sd_official_path', None)
        if vae_path is None:
            # 默认使用SD 1.5的VAE
            vae_path = "stabilityai/sd-vae-ft-mse"  # SD 1.5官方VAE
        
        print(f"=> Loading SD official VAE from: {vae_path}")
        
        # 更激进的优化：如果检测到缓存，直接使用本地文件

        import time
        start_time = time.time()
        
        # ✅ 检查是否是本地路径
        if os.path.exists(vae_path) and os.path.isdir(vae_path):
            print(f"  ✓ Using local VAE path")
            use_local_only = True
        else:
            # HuggingFace 模型ID，检查是否有缓存
            cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
            model_id = vae_path.replace("/", "--")
            cache_path = os.path.join(cache_dir, f"models--{model_id}")
            
            if os.path.exists(cache_path):
                print(f"  ✓ Found cached VAE, using local files only")
                use_local_only = True
            else:
                print(f"  ⏳ No cache found, will download (~335MB, may take 2-5 minutes)")
                use_local_only = False
        
        print(f"  ⏳ Loading VAE model...")
        
        try:
            self.vae = AutoencoderKL.from_pretrained(
                vae_path,
                torch_dtype=torch.float32,
                local_files_only=use_local_only,  # 如果有缓存，跳过网络检查
            )
            load_time = time.time() - start_time
            print(f"  ✓ VAE loaded in {load_time:.1f} seconds")
        except Exception as e:
            print(f"  ❌ Error loading VAE: {e}")
            raise
        
        # SD官方VAE的scaling_factor通常是0.18215（SD 1.x）或0.13025（SD 2.x）
        # 如果配置中有指定，使用配置的值，否则使用默认值
        self.scaling_factor = getattr(vae_config, 'scaling_factor', 0.18215)
        
        # SD官方VAE的latent通道数是4
        self.z_channels = 4
        
        print(f"=> SD official VAE loaded. Scaling factor: {self.scaling_factor}")
    
    def encode(self, x):
        """
        编码图像到latent空间
        注意：SD官方VAE期望输入在[-1, 1]范围，输出也是[-1, 1]
        """
        # 改进的范围检查和转换：确保输入在正确的范围内
        x_min = x.min().item()
        x_max = x.max().item()
        
        # 如果输入在[0, 1]范围，转换为[-1, 1]
        if x_min >= 0 and x_max <= 1:
            x = x * 2.0 - 1.0
        elif x_min < -1.1 or x_max > 1.1:
            # ✅ 关键修复：不要做 per-image min-max normalize
            # 原因：min-max 会改变每张图的对比度/能量分布（尤其是纹理/高频幅度），
            # 这会让“VAE单独看起来没问题，但和扩散结合后高频消失/过平滑”非常常见。
            #
            # 正确做法是：
            # - 明确你的数据应该是什么范围（推荐训练/推理都保持 ToTensor 的 [0,1]）
            # - 如果出现越界，最多做保护性 clamp，并打印强提示让你去修数据管线
            #
            # 如确实需要旧行为（min-max），建议用一个显式开关控制，而不是默认发生。
            allow_minmax = getattr(self.config.vae, 'allow_per_image_minmax', False)
            if allow_minmax:
                print(
                    f"  ⚠️ Warning: Input range [{x_min:.4f}, {x_max:.4f}] outside expected [-1,1]/[0,1]. "
                    f"Applying per-image min-max because vae.allow_per_image_minmax=True (NOT recommended)."
                )
                x = (x - x.min()) / (x.max() - x.min() + 1e-8)
                x = x * 2.0 - 1.0
            else:
                print(
                    f"  ⚠️ Warning: Input range [{x_min:.4f}, {x_max:.4f}] outside expected [-1,1]/[0,1]. "
                    f"Clamping to [-1,1]. Fix your data pipeline to keep inputs in [0,1] (preferred)."
                )
                x = x.clamp(-1.0, 1.0)
        # 如果已经在[-1, 1]范围内（或接近），直接使用
        # 注意：不在encode时clamp，让VAE自然处理
        
        # 使用SD官方VAE编码
        with torch.no_grad():
            posterior = self.vae.encode(x)
        
        # 返回一个兼容DiagonalGaussianDistribution的对象
        # SD官方VAE返回的是diffusers的DiagonalGaussianDistribution
        # 我们需要创建一个包装来兼容现有接口
        return SDPosteriorWrapper(posterior)
    
    def decode(self, z):
        """
        从latent空间解码图像（标准LDM实现）
        注意：需要先除以scaling_factor，因为get_latents已经应用了scaling_factor
        SD官方VAE输出范围是[-1, 1]，转换为[0, 1]以与现有代码兼容
        
        重要：不在latent空间进行clamp，只在最终pixel输出时clamp
        """
        # 先除以scaling_factor，恢复到SD官方VAE的原始范围
        z = z / self.scaling_factor
        
        # 只处理NaN/Inf，不进行latent clamp（这会破坏latent几何）
        if torch.isnan(z).any() or torch.isinf(z).any():
            print(f"  ⚠️ Warning: Latent contains NaN/Inf before decode: [{z.min():.4f}, {z.max():.4f}]")
            z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 使用SD官方VAE解码
        with torch.no_grad():
            decoded = self.vae.decode(z).sample
        
        # 检查解码结果是否异常
        if torch.isnan(decoded).any() or torch.isinf(decoded).any():
            print(f"  ⚠️ Warning: VAE decode contains NaN/Inf, replacing with zeros")
            decoded = torch.nan_to_num(decoded, nan=0.0, posinf=1.0, neginf=-1.0)
        
        # SD官方VAE输出范围是[-1, 1]，转换为[0, 1]以与现有代码兼容
        decoded = (decoded + 1.0) / 2.0
        
        # ✅ 只在最终pixel输出时clamp（这是唯一应该clamp的地方）
        # 注意：不过度clamp，只在必要时确保在[0,1]范围内
        decoded = torch.clamp(decoded, 0.0, 1.0)
        
        return decoded
    
    def forward(self, x, sample_posterior=True):
        """前向传播"""
        posterior = self.encode(x)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        dec = self.decode(z)
        return dec, posterior
    
    def get_latents(self, x, sample=True):
        """
        获取latent表示（用于扩散模型训练）
        注意：SD官方VAE的latent已经通过scaling_factor缩放
        """
        posterior = self.encode(x)
        if sample:
            z = posterior.sample()
        else:
            z = posterior.mode()
        # SD官方VAE的latent已经通过scaling_factor处理，直接返回
        return z * self.scaling_factor


class SDPosteriorWrapper:
    """包装SD官方VAE的posterior，使其兼容DiagonalGaussianDistribution接口"""
    def __init__(self, posterior):
        self.posterior = posterior
        # diffusers的AutoencoderKL.encode()返回的对象有latent_dist属性
        if hasattr(posterior, 'latent_dist'):
            self.latent_dist = posterior.latent_dist
        else:
            # 如果直接是latent_dist，直接使用
            self.latent_dist = posterior
    
    def sample(self):
        """采样"""
        if hasattr(self.latent_dist, 'sample'):
            return self.latent_dist.sample()
        else:
            # 如果没有sample方法，尝试使用mode
            return self.mode()
    
    def mode(self):
        """返回均值（确定性编码）"""
        # diffusers的latent_dist通常有mode()方法，或者可以直接访问mean
        if hasattr(self.latent_dist, 'mode'):
            return self.latent_dist.mode()
        elif hasattr(self.latent_dist, 'mean'):
            return self.latent_dist.mean
        elif hasattr(self.posterior, 'latents'):
            # 有些版本可能直接有latents属性
            return self.posterior.latents
        else:
            # 最后尝试：如果有sample方法，使用sample但设置deterministic
            if hasattr(self.latent_dist, 'sample'):
                # 尝试获取mean
                try:
                    # 对于DiagonalGaussianDistribution，mean通常在parameters中
                    if hasattr(self.latent_dist, 'parameters'):
                        params = self.latent_dist.parameters
                        if params.shape[1] % 2 == 0:
                            mean = params[:, :params.shape[1]//2]
                            return mean
                except:
                    pass
            raise AttributeError("Cannot find mean/mode in SD VAE posterior")
    
    def kl(self, other=None):
        """计算KL散度（SD官方VAE可能不支持，返回0）"""
        # SD官方VAE的posterior可能没有kl方法，返回0
        if hasattr(self.latent_dist, 'kl'):
            try:
                return self.latent_dist.kl()
            except:
                pass
        
        # 返回与batch size匹配的零张量
        try:
            sample = self.mode()
            batch_size = sample.shape[0]
            return torch.zeros(batch_size, device=sample.device, dtype=sample.dtype)
        except:
            # 如果无法获取batch size，返回标量0
            return torch.tensor(0.0)
