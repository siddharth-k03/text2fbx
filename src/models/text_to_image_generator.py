"""
Text-to-Image Generator for Medical Structures
Uses Stable Diffusion fine-tuned on medical datasets
"""

import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from PIL import Image
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class MedicalTextToImageGenerator:
    """
    Generates 2D medical images from text descriptions
    Can be fine-tuned on medical datasets
    """
    
    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-2-1",
        device: str = None,
        use_medical_checkpoint: bool = False,
        checkpoint_path: Optional[str] = None
    ):
        """
        Initialize text-to-image generator
        
        Args:
            model_id: Base Stable Diffusion model
            device: Device to use
            use_medical_checkpoint: Whether to load fine-tuned medical model
            checkpoint_path: Path to fine-tuned checkpoint
        """
        
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        logger.info(f"Initializing Text-to-Image Generator on {device}")
        
        # Load base model
        logger.info(f"Loading base model: {model_id}")
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            safety_checker=None
        )
        
        # Use DDIM scheduler for faster generation
        self.pipeline.scheduler = DDIMScheduler.from_config(
            self.pipeline.scheduler.config
        )
        
        # Load fine-tuned checkpoint if specified
        if use_medical_checkpoint and checkpoint_path:
            logger.info(f"Loading medical checkpoint from {checkpoint_path}")
            self._load_checkpoint(checkpoint_path)
        
        self.pipeline.to(device)
        
        # Enable memory optimizations
        if device == "cuda":
            self.pipeline.enable_xformers_memory_efficient_attention()
        self.pipeline.enable_vae_slicing()
        
        # Medical-specific prompt templates
        self.prompt_templates = {
            'anatomical': "medical illustration of {structure}, anatomically accurate, detailed, clinical style",
            'diagram': "anatomical diagram of {structure}, labeled, educational, medical textbook style",
            'realistic': "realistic 3D render of {structure}, medical visualization, highly detailed",
            'schematic': "schematic drawing of {structure}, cross-section view, medical diagram"
        }
        
        logger.info("✓ Text-to-Image generator ready")
    
    def generate_medical_image(
        self,
        text_description: str,
        style: str = 'anatomical',
        num_images: int = 1,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[str] = None,
        seed: Optional[int] = None
    ) -> List[Image.Image]:
        """
        Generate medical image from text description
        
        Args:
            text_description: Description of medical structure
            style: Prompt style ('anatomical', 'diagram', 'realistic', 'schematic')
            num_images: Number of images to generate
            num_inference_steps: Diffusion steps (lower=faster)
            guidance_scale: How closely to follow prompt
            negative_prompt: What to avoid
            seed: Random seed for reproducibility
            
        Returns:
            List of generated PIL images
        """
        
        # Format prompt with template
        if style in self.prompt_templates:
            prompt = self.prompt_templates[style].format(structure=text_description)
        else:
            prompt = text_description
        
        # Add medical-specific positive prompt
        prompt = f"{prompt}, high quality, detailed anatomy, medical accuracy"
        
        # Default negative prompt for medical images
        if negative_prompt is None:
            negative_prompt = "blurry, distorted, unrealistic, cartoon, artistic, low quality, deformed anatomy"
        
        logger.info(f"Generating medical image: '{text_description}'")
        logger.info(f"Full prompt: '{prompt}'")
        
        # Set seed for reproducibility
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Generate images
        with torch.inference_mode():
            output = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_images_per_prompt=num_images,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                height=512,
                width=512
            )
        
        images = output.images
        logger.info(f"✓ Generated {len(images)} images")
        
        return images
    
    def generate_with_variations(
        self,
        text_description: str,
        num_variations: int = 4,
        **kwargs
    ) -> List[Image.Image]:
        """
        Generate multiple variations of the same description
        Useful for selecting the best result
        """
        
        all_images = []
        for i in range(num_variations):
            logger.info(f"Generating variation {i+1}/{num_variations}")
            images = self.generate_medical_image(
                text_description=text_description,
                num_images=1,
                seed=i if 'seed' not in kwargs else kwargs['seed'] + i,
                **{k: v for k, v in kwargs.items() if k != 'seed'}
            )
            all_images.extend(images)
        
        return all_images
    
    def _load_checkpoint(self, checkpoint_path: str):
        """Load fine-tuned checkpoint"""
        try:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            
            # Load UNet weights if fine-tuned
            if 'unet' in state_dict:
                self.pipeline.unet.load_state_dict(state_dict['unet'])
                logger.info("✓ Loaded fine-tuned UNet")
            
            # Load text encoder if fine-tuned
            if 'text_encoder' in state_dict:
                self.pipeline.text_encoder.load_state_dict(state_dict['text_encoder'])
                logger.info("✓ Loaded fine-tuned text encoder")
            
        except Exception as e:
            logger.warning(f"Failed to load checkpoint: {e}")
            logger.info("Using base model weights")
    
    def save_checkpoint(self, checkpoint_path: str):
        """Save current model state"""
        state_dict = {
            'unet': self.pipeline.unet.state_dict(),
            'text_encoder': self.pipeline.text_encoder.state_dict()
        }
        torch.save(state_dict, checkpoint_path)
        logger.info(f"✓ Saved checkpoint to {checkpoint_path}")


class MedicalTextEncoder:
    """
    Text encoder specifically for medical descriptions
    Maps text to embeddings for 3D generation
    """
    
    def __init__(self, device: str = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        
        # Use CLIP text encoder
        from transformers import CLIPTextModel, CLIPTokenizer
        
        model_id = "openai/clip-vit-large-patch14"
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.text_encoder = CLIPTextModel.from_pretrained(model_id).to(device)
        
        logger.info("✓ Medical text encoder ready")
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to embedding"""
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Encode
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings
    
    def encode_batch(self, texts: List[str]) -> torch.Tensor:
        """Encode multiple texts"""
        
        inputs = self.tokenizer(
            texts,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.text_encoder(**inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings


if __name__ == "__main__":
    # Test the generator
    print("Testing Medical Text-to-Image Generator...")
    
    generator = MedicalTextToImageGenerator()
    
    # Test text descriptions
    test_descriptions = [
        "human heart with four chambers",
        "anatomical liver with blood vessels",
        "human kidney cross-section"
    ]
    
    for desc in test_descriptions:
        print(f"\nGenerating: {desc}")
        images = generator.generate_medical_image(
            text_description=desc,
            style='anatomical',
            num_images=1,
            num_inference_steps=20  # Reduced for testing
        )
        print(f"✓ Generated {len(images)} image(s)")
        
        # Optionally save
        # images[0].save(f"test_{desc.replace(' ', '_')}.png")
    
    print("\n✓ Text-to-Image generator test complete!")
