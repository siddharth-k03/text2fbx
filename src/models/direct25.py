"""
Direct2.5 Model Wrapper for Text2FBX Pipeline
Interfaces with Apple's ml-direct2.5 implementation
"""

import torch
import torch.nn as nn
import numpy as np
import logging
from typing import Dict, Optional, Tuple
from pathlib import Path
import sys
import os

# Try to import diffusers for Stable Diffusion base
try:
    from diffusers import StableDiffusionPipeline, DDIMScheduler
    from diffusers.models import AutoencoderKL, UNet2DConditionModel
except ImportError:
    logging.warning("diffusers not installed. Direct2.5 functionality will be limited.")

logger = logging.getLogger(__name__)


class Direct25Model(nn.Module):
    """Direct2.5 multi-view diffusion model wrapper"""
    
    def __init__(
        self,
        checkpoint: str = "models/direct25_base.safetensors",
        device: torch.device = None,
        use_xformers: bool = True,
        mixed_precision: bool = True,
        apple_repo_path: Optional[str] = None
    ):
        """
        Initialize Direct2.5 model
        
        Args:
            checkpoint: Path to model checkpoint
            device: Torch device
            use_xformers: Whether to use xformers for efficient attention
            mixed_precision: Whether to use FP16
            apple_repo_path: Path to cloned Apple ml-direct2.5 repo
        """
        super().__init__()
        
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_xformers = use_xformers
        self.mixed_precision = mixed_precision and torch.cuda.is_available()
        self.checkpoint_path = Path(checkpoint)
        
        # Resolve default Apple repo path if not provided
        repo_root = Path(__file__).resolve().parents[2]
        default_apple_path = repo_root / "external" / "ml-direct2.5"
        candidate_path = Path(apple_repo_path) if apple_repo_path else default_apple_path
        
        # If Apple repo is available, add to path and load implementation
        if candidate_path.exists():
            sys.path.insert(0, str(candidate_path))
            self.apple_repo_path = candidate_path
            self._load_apple_implementation()
        else:
            logger.warning(f"Apple repo not found at {candidate_path}. Using fallback implementation.")
            self._load_fallback_implementation()
            
    def _load_apple_implementation(self):
        """Load Apple's Direct2.5 implementation"""
        try:
            # Import Apple's modules
            from diffusion.gaussian_diffusion import GaussianDiffusion
            from diffusion.respace import SpacedDiffusion
            
            # Load config
            import yaml
            config_path = self.apple_repo_path / "configs" / "default-256-iter.yaml"
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f)
                
            # Initialize diffusion model
            self.diffusion_model = self._setup_apple_diffusion()
            
            logger.info("Apple Direct2.5 implementation loaded successfully")
            self.use_apple = True
            
        except Exception as e:
            logger.error(f"Failed to load Apple implementation: {e}")
            logger.info("Falling back to custom implementation")
            self._load_fallback_implementation()
            
    def _setup_apple_diffusion(self):
        """Setup Apple's diffusion model"""
        # This would integrate with Apple's actual implementation
        # For now, returning a placeholder
        logger.info("Setting up Apple diffusion model...")
        return None
        
    def _load_fallback_implementation(self):
        """Load fallback implementation using diffusers"""
        self.use_apple = False
        
        try:
            # Use Stable Diffusion as base (similar architecture)
            logger.info("Loading fallback diffusion model...")
            
            # Initialize scheduler
            self.scheduler = DDIMScheduler(
                beta_start=0.00085,
                beta_end=0.012,
                beta_schedule="scaled_linear",
                clip_sample=False,
                set_alpha_to_one=False
            )
            
            # Initialize UNet for multi-view generation
            self.unet = UNet2DConditionModel(
                sample_size=32,  # Latent size
                in_channels=4,
                out_channels=4,
                layers_per_block=2,
                block_out_channels=(320, 640, 1280, 1280),
                down_block_types=(
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "CrossAttnDownBlock2D",
                    "DownBlock2D",
                ),
                up_block_types=(
                    "UpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                    "CrossAttnUpBlock2D",
                ),
                cross_attention_dim=768,  # CLIP embedding size
                attention_head_dim=8,
                use_linear_projection=False,
                num_class_embeds=None,
            ).to(self.device)
            
            # Initialize VAE for decoding
            self.vae = AutoencoderKL(
                in_channels=3,
                out_channels=3,
                down_block_types=["DownEncoderBlock2D"] * 4,
                up_block_types=["UpDecoderBlock2D"] * 4,
                block_out_channels=(128, 256, 512, 512),
                layers_per_block=2,
                latent_channels=4,
            ).to(self.device)
            
            if self.mixed_precision:
                self.unet = self.unet.half()
                self.vae = self.vae.half()
                
            # Enable xformers if available
            if self.use_xformers:
                try:
                    self.unet.enable_xformers_memory_efficient_attention()
                    logger.info("XFormers enabled for UNet")
                except:
                    logger.warning("XFormers not available")
                    
        except Exception as e:
            logger.error(f"Failed to load fallback model: {e}")
            # Create dummy model for testing
            self.unet = None
            self.vae = None
            
    @torch.no_grad()
    def generate(
        self,
        text_embedding: torch.Tensor,
        num_views: int = 3,
        resolution: int = 192,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Generate multi-view images from text embedding
        
        Args:
            text_embedding: CLIP text embedding
            num_views: Number of views to generate (3 for triplane)
            resolution: Output resolution
            num_inference_steps: Number of denoising steps
            guidance_scale: Classifier-free guidance scale
            seed: Random seed
            
        Returns:
            Dictionary with 'normals' and 'images' tensors
        """
        if seed is not None:
            torch.manual_seed(seed)
            
        if self.use_apple and self.diffusion_model is not None:
            return self._generate_apple(
                text_embedding, num_views, resolution, 
                num_inference_steps, guidance_scale
            )
        else:
            return self._generate_fallback(
                text_embedding, num_views, resolution,
                num_inference_steps, guidance_scale
            )
            
    def _generate_apple(
        self,
        text_embedding: torch.Tensor,
        num_views: int,
        resolution: int,
        num_inference_steps: int,
        guidance_scale: float
    ) -> Dict[str, torch.Tensor]:
        """Generate using Apple's implementation"""
        # This would call Apple's actual generation code
        # Placeholder for now
        logger.info("Generating with Apple Direct2.5...")
        
        # Return dummy data for testing
        batch_size = text_embedding.shape[0] // 2  # Account for negative prompt
        normals = torch.randn(num_views, resolution, resolution, 3).to(self.device)
        images = torch.randn(num_views, resolution, resolution, 3).to(self.device)
        
        return {
            'normals': normals,
            'images': images,
            'depth': torch.randn(num_views, resolution, resolution, 1).to(self.device)
        }
        
    def _generate_fallback(
        self,
        text_embedding: torch.Tensor,
        num_views: int,
        resolution: int,
        num_inference_steps: int,
        guidance_scale: float
    ) -> Dict[str, torch.Tensor]:
        """Generate using fallback implementation"""
        logger.info(f"Generating {num_views} views at {resolution}x{resolution}")
        
        if self.unet is None or self.vae is None:
            # Return dummy data if models not loaded
            logger.warning("Models not loaded, returning dummy data")
            normals = torch.randn(num_views, resolution, resolution, 3).to(self.device)
            images = torch.randn(num_views, resolution, resolution, 3).to(self.device)
            return {'normals': normals, 'images': images}
        
        # Initialize latents
        latent_size = resolution // 8  # VAE downscaling factor
        latents = torch.randn(
            (num_views, 4, latent_size, latent_size),
            device=self.device,
            dtype=torch.float16 if self.mixed_precision else torch.float32
        )
        
        # Setup scheduler
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        latents = latents * self.scheduler.init_noise_sigma
        
        # Prepare text embeddings for CFG
        text_embeddings = text_embedding.repeat(num_views, 1)
        
        # Denoising loop
        for t in self.scheduler.timesteps:
            # Expand latents for CFG
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict noise
            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                noise_pred = self.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=text_embeddings,
                ).sample
            
            # Perform CFG
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)
            
            # Compute previous noisy sample
            latents = self.scheduler.step(noise_pred, t, latents).prev_sample
            
        # Decode latents to images
        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            images = self.vae.decode(latents / 0.18215).sample
            
        # Generate normals from images (simplified)
        normals = self._images_to_normals(images)
        
        # Convert to expected format
        images = (images + 1) / 2  # [-1, 1] to [0, 1]
        images = images.permute(0, 2, 3, 1)  # BCHW to BHWC
        normals = normals.permute(0, 2, 3, 1)  # BCHW to BHWC
        
        return {
            'normals': normals,
            'images': images,
            'depth': self._estimate_depth(images)
        }
        
    def _images_to_normals(self, images: torch.Tensor) -> torch.Tensor:
        """Convert images to normal maps (simplified)"""
        # Use Sobel filters to estimate normals
        from torch.nn.functional import conv2d
        
        # Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                               dtype=images.dtype, device=images.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                               dtype=images.dtype, device=images.device).view(1, 1, 3, 3)
        
        # Convert to grayscale
        gray = images.mean(dim=1, keepdim=True)
        
        # Compute gradients
        grad_x = conv2d(gray, sobel_x, padding=1)
        grad_y = conv2d(gray, sobel_y, padding=1)
        
        # Compute normals
        grad_z = torch.ones_like(grad_x)
        normals = torch.cat([grad_x, grad_y, grad_z], dim=1)
        normals = normals / (normals.norm(dim=1, keepdim=True) + 1e-8)
        
        # Map to [0, 1] for visualization
        normals = (normals + 1) / 2
        
        return normals
        
    def _estimate_depth(self, images: torch.Tensor) -> torch.Tensor:
        """Estimate depth from images (placeholder)"""
        # In a real implementation, this would use a depth estimation model
        # For now, return a simple gradient
        b, h, w, c = images.shape
        depth = torch.linspace(0, 1, h, device=images.device).view(1, h, 1, 1)
        depth = depth.expand(b, h, w, 1)
        return depth
        
    def generate_triplane(
        self,
        text_embedding: torch.Tensor,
        resolution: int = 192
    ) -> torch.Tensor:
        """
        Generate triplane representation for 3D reconstruction
        
        Args:
            text_embedding: CLIP text embedding
            resolution: Resolution for each plane
            
        Returns:
            Triplane tensor [3, H, W, C]
        """
        # Generate 3 orthogonal views
        outputs = self.generate(
            text_embedding,
            num_views=3,  # XY, XZ, YZ planes
            resolution=resolution,
            num_inference_steps=50,
            guidance_scale=7.5
        )
        
        # Use normals as triplane features
        triplane = outputs['normals']
        
        return triplane
        
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return
            
        try:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            
            if self.unet is not None:
                self.unet.load_state_dict(state_dict.get('unet', {}), strict=False)
            if self.vae is not None:
                self.vae.load_state_dict(state_dict.get('vae', {}), strict=False)
                
            logger.info(f"Loaded checkpoint from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")