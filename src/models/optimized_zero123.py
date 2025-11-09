"""
Optimized Zero123 Generator for Medical 3D Generation
Implements batched processing, DDIM scheduler, and memory-efficient attention
"""

import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Optional
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from diffusers import DDIMScheduler
from samrudh_zero123_pipeline import Zero1to3StableDiffusionPipeline


class OptimizedZero123Generator:
    """
    Optimized Zero123 generator with medical-grade settings:
    - 32 views for complete coverage
    - 512x512 resolution
    - Batched processing for speed
    - DDIM scheduler for efficiency
    """
    
    def __init__(
        self,
        model_path: str = "models/zero123-xl",
        device: str = None,
        batch_size: int = 4
    ):
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.batch_size = batch_size
        print(f"Using device: {device}")
        
        print(f"Loading Zero123 model from {model_path}...")
        self.pipeline = Zero1to3StableDiffusionPipeline.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            safety_checker=None
        ).to(device)
        
        # Optimization 1: Use DDIM scheduler (faster convergence)
        print("Setting up DDIM scheduler...")
        self.pipeline.scheduler = DDIMScheduler.from_config(
            self.pipeline.scheduler.config
        )
        
        # Optimization 2: Enable xformers memory-efficient attention
        print("Enabling xformers attention...")
        try:
            self.pipeline.unet.enable_xformers_memory_efficient_attention()
            print("✓ xformers enabled")
        except Exception as e:
            print(f"⚠ xformers not available: {e}")
        
        # Enable VAE slicing for memory efficiency
        self.pipeline.enable_vae_slicing()
        
        print("✓ Zero123 generator ready!")
        
    def generate_medical_views(
        self,
        reference_image: Image.Image,
        num_views: int = 32,
        elevation_angles: Optional[List[float]] = None,
        image_size: int = 512,
        num_inference_steps: int = 35,  # Reduced from 50 for speed
        guidance_scale: float = 4.0,
    ) -> List[Dict]:
        """
        Generate multiple views of a medical object.
        
        Args:
            reference_image: Input medical image
            num_views: Number of views to generate (default: 32)
            elevation_angles: List of elevation angles (default: [0, 15, 30])
            image_size: Output image size (default: 512)
            num_inference_steps: Diffusion steps (default: 35)
            guidance_scale: Guidance strength (default: 4.0)
            
        Returns:
            List of dicts with 'image', 'pose', 'azimuth', 'elevation', 'index'
        """
        
        if elevation_angles is None:
            elevation_angles = [0, 15, 30]  # Multiple elevations for better coverage
        
        views = []
        total_views = num_views * len(elevation_angles)
        
        print(f"\nGenerating {total_views} views ({num_views} azimuth × {len(elevation_angles)} elevation)...")
        print(f"Settings: {image_size}x{image_size}, {num_inference_steps} steps")
        
        view_index = 0
        
        for elevation in elevation_angles:
            # Generate azimuth angles uniformly around the object
            azimuths = np.linspace(0, 360, num_views, endpoint=False)
            
            # Process in batches for speed
            for batch_start in range(0, num_views, self.batch_size):
                batch_end = min(batch_start + self.batch_size, num_views)
                batch_azimuths = azimuths[batch_start:batch_end]
                actual_batch_size = len(batch_azimuths)
                
                # Prepare batch inputs
                batch_images = [reference_image] * actual_batch_size
                batch_poses = [[az, elevation, 1.5] for az in batch_azimuths]
                
                # Generate batch
                # Use autocast only on CUDA (MPS doesn't support it yet)
                if self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        outputs = self.pipeline(
                            input_imgs=batch_images,
                            prompt_imgs=batch_images,
                            poses=batch_poses,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                            height=image_size,
                            width=image_size
                        )
                else:
                    outputs = self.pipeline(
                        input_imgs=batch_images,
                        prompt_imgs=batch_images,
                        poses=batch_poses,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        height=image_size,
                        width=image_size
                    )
                
                # Store results
                for i, (img, az) in enumerate(zip(outputs.images, batch_azimuths)):
                    views.append({
                        'image': img,
                        'pose': [az, elevation, 1.5],
                        'azimuth': az,
                        'elevation': elevation,
                        'index': view_index
                    })
                    view_index += 1
                    
                print(f"  Generated views {view_index}/{total_views}")
                
                # Clear cache between batches
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                elif self.device == "mps":
                    torch.mps.empty_cache()
        
        print(f"✓ Generated all {total_views} views!")
        return views
    
    def save_views(self, views: List[Dict], output_dir: str = "test_data/views"):
        """Save generated views to disk"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nSaving {len(views)} views to {output_dir}...")
        for view in views:
            filename = f"view_{view['index']:03d}_az{view['azimuth']:.1f}_el{view['elevation']:.1f}.png"
            filepath = os.path.join(output_dir, filename)
            view['image'].save(filepath)
        
        print(f"✓ Saved all views to {output_dir}")


if __name__ == "__main__":
    # Quick test
    print("Testing OptimizedZero123Generator...")
    
    # Create a dummy image for testing
    test_img = Image.new('RGB', (512, 512), color='red')
    
    gen = OptimizedZero123Generator(batch_size=4)
    views = gen.generate_medical_views(test_img, num_views=8, elevation_angles=[0])
    
    print(f"\n✓ Test complete! Generated {len(views)} views")
