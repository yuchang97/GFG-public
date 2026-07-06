"""SD v1.5 Neural Tangent Projection detector (used by Step 1a).

Wraps a frozen Stable Diffusion v1.5 (VAE + UNet). For each frame it:
1. encodes the frame into the VAE latent space;
2. estimates the latent score direction via a one-step reverse-diffusion (-eps);
3. maps that direction back to pixel space with the Jacobian-Vector Product (JVP) of
   the VAE decoder — i.e. the tangent-projected motion delta_pred.
This is the geometric operator behind the GFG kinetic feature.
"""

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch.nn.functional as F

class SDDetector:
    def __init__(self, device="cuda", model_id="./checkpoint/stable-diffusion-v1-5"):
        self.device = device
        self.dtype = torch.float32 # JVP 建议使用 float32
        
        # 加载完整的 LDM 模型（包含 VAE 和 UNet）
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id, torch_dtype=self.dtype, safety_checker=None
        ).to(device)

        # 使用 DDIM，且确保 scheduler.add_noise 可用
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.num_train_timesteps = int(self.pipe.scheduler.config.num_train_timesteps)
        
        self.pipe.vae.requires_grad_(False)
        self.pipe.unet.requires_grad_(False)
        self.pipe.text_encoder.requires_grad_(False)

        self.pipe.vae.eval()
        self.pipe.unet.eval()
        self.pipe.text_encoder.eval()
        
        # 预计算空文本 Embedding
        self.empty_text_embed = self._get_empty_text_embeds()

    def _get_empty_text_embeds(self):
        prompt = ""
        text_input = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            text_embeddings = self.pipe.text_encoder(text_input.input_ids.to(self.device))[0]
        return text_embeddings

    def preprocess(self, image_tensor):
        # SD v1.5 标准输入是 512x512。
        # 注意：本仓库的 dataset.py 输出已经是 [-1, 1]，这里不要再做 x*2-1。
        x = F.interpolate(image_tensor, size=(224, 224), mode="bilinear", align_corners=False)
        return x.to(self.device, dtype=self.dtype)

    def run_detection(self, image_tensor, t_ratio=0.005):
        return self.extract_jvp_feature(image_tensor, t_ratio=t_ratio)

    def extract_jvp_feature(self, image_tensor, t_ratio=0.005):
        # 1. 映射到潜空间 (Latent Mapping)
        img = self.preprocess(image_tensor)
        with torch.no_grad():
            latents = self.pipe.vae.encode(img).latent_dist.mode()
            latents = latents * self.pipe.vae.config.scaling_factor

        # 2. 获取潜空间流向 (v_score)
        with torch.no_grad():
            noise = torch.randn_like(latents)
            t_val = int(float(t_ratio) * self.num_train_timesteps)
            t_val = max(0, min(t_val, self.num_train_timesteps - 1))
            t = torch.full((latents.shape[0],), t_val, device=self.device, dtype=torch.long)
            noisy_latents = self.pipe.scheduler.add_noise(latents, noise, t)
            # UNet 输出 epsilon；Score 方向取 -epsilon
            eps_pred = self.pipe.unet(
                noisy_latents,
                t,
                encoder_hidden_states=self.empty_text_embed.repeat(latents.shape[0], 1, 1),
            ).sample
            v_score = (-eps_pred).detach()

        # 3. 切空间投影 (JVP 操作) - 核心逻辑
        def decode_fn(z):
            return self.pipe.vae.decode(z / self.pipe.vae.config.scaling_factor).sample

        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
            _, delta_pred = torch.autograd.functional.jvp(
                decode_fn,
                (latents.detach(),),
                (v_score,),
                create_graph=False,
                strict=False,
            )
        return delta_pred # 返回 [B, 3, 512, 512]