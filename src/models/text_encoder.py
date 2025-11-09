"""
CLIP Text Encoder for Text2FBX Pipeline
Uses Hugging Face transformers to encode text prompts
"""

import torch
import torch.nn as nn
from typing import Union, List
import logging
from transformers import CLIPModel, CLIPTokenizer, CLIPTextModel
import numpy as np

logger = logging.getLogger(__name__)


class CLIPTextEncoder(nn.Module):
    """CLIP text encoder wrapper for text-to-3D generation"""
    
    def __init__(
        self,
        model_name: str = "openai/clip-vit-large-patch14",
        device: torch.device = None,
        use_fp16: bool = True,
        max_length: int = 77,
        cache_dir: str = "./models/clip_cache"
    ):
        """
        Initialize CLIP text encoder
        
        Args:
            model_name: Hugging Face model identifier
            device: Torch device for computation
            use_fp16: Whether to use mixed precision
            max_length: Maximum token length
            cache_dir: Directory to cache downloaded models
        """
        super().__init__()
        
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and torch.cuda.is_available()
        self.max_length = max_length
        
        logger.info(f"Loading CLIP model: {model_name}")
        
        # Load tokenizer and model
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model_name,
            cache_dir=cache_dir
        )
        
        # Load just the text encoder part of CLIP
        self.text_model = CLIPTextModel.from_pretrained(
            model_name,
            cache_dir=cache_dir
        ).to(self.device)
        
        # Load the full CLIP model for projection
        self.clip_model = CLIPModel.from_pretrained(
            model_name,
            cache_dir=cache_dir
        ).to(self.device)
        
        # Convert to fp16 if requested
        if self.use_fp16:
            self.text_model = self.text_model.half()
            self.clip_model = self.clip_model.half()
            
        # Set to eval mode
        self.text_model.eval()
        self.clip_model.eval()
        
        # Freeze parameters
        for param in self.text_model.parameters():
            param.requires_grad = False
        for param in self.clip_model.parameters():
            param.requires_grad = False
            
        logger.info(f"CLIP text encoder loaded on {self.device}")
        
    @torch.no_grad()
    def encode(
        self,
        text: Union[str, List[str]],
        return_pooled: bool = True,
        return_projected: bool = True
    ) -> torch.Tensor:
        """
        Encode text prompt(s) to embeddings
        
        Args:
            text: Single prompt or list of prompts
            return_pooled: Return pooled output
            return_projected: Return projected embeddings (for alignment with vision)
            
        Returns:
            Text embeddings tensor
        """
        # Ensure text is a list
        if isinstance(text, str):
            text = [text]
            
        # Tokenize
        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        ).to(self.device)
        
        # Get text features
        if return_projected:
            # Use full CLIP model to get projected features
            text_features = self.clip_model.get_text_features(**inputs)
            # Normalize for cosine similarity
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        else:
            # Use just text encoder
            outputs = self.text_model(**inputs)
            if return_pooled:
                text_features = outputs.pooler_output
            else:
                text_features = outputs.last_hidden_state
                
        return text_features
    
    def encode_with_negatives(
        self,
        prompt: str,
        negative_prompt: str = None,
        guidance_scale: float = 7.5
    ) -> dict:
        """
        Encode prompt with negative prompt for classifier-free guidance
        
        Args:
            prompt: Main text prompt
            negative_prompt: Negative prompt for guidance
            guidance_scale: Scale factor for classifier-free guidance
            
        Returns:
            Dictionary with embeddings and guidance info
        """
        # Encode positive prompt
        text_embeddings = self.encode(prompt)
        
        # Encode negative prompt if provided
        if negative_prompt is not None:
            neg_embeddings = self.encode(negative_prompt)
        else:
            # Use empty string as default negative
            neg_embeddings = self.encode("")
            
        return {
            'text_embeddings': text_embeddings,
            'negative_embeddings': neg_embeddings,
            'guidance_scale': guidance_scale,
            'combined': torch.cat([neg_embeddings, text_embeddings], dim=0)
        }
    
    def get_text_embeds_for_direct25(
        self,
        prompt: str,
        negative_prompt: str = ""
    ) -> torch.Tensor:
        """
        Get text embeddings formatted for Direct2.5 model
        
        Args:
            prompt: Text prompt
            negative_prompt: Negative prompt
            
        Returns:
            Concatenated embeddings for Direct2.5
        """
        # Direct2.5 expects CLIP embeddings in specific format
        text_embeds = self.encode(prompt, return_projected=True)
        uncond_embeds = self.encode(negative_prompt if negative_prompt else "", return_projected=True)
        
        # Concatenate for classifier-free guidance
        # Shape: [2, embed_dim] where [0] is negative, [1] is positive
        text_embeds = torch.cat([uncond_embeds, text_embeds], dim=0)
        
        return text_embeds
    
    def interpolate_embeddings(
        self,
        text1: str,
        text2: str,
        alpha: float = 0.5
    ) -> torch.Tensor:
        """
        Interpolate between two text embeddings
        
        Args:
            text1: First text prompt
            text2: Second text prompt
            alpha: Interpolation factor (0 = text1, 1 = text2)
            
        Returns:
            Interpolated embedding
        """
        embed1 = self.encode(text1)
        embed2 = self.encode(text2)
        
        # Spherical interpolation for normalized embeddings
        omega = torch.acos((embed1 * embed2).sum(dim=-1).clamp(-1, 1))
        sin_omega = torch.sin(omega)
        
        if sin_omega.abs() < 1e-5:
            # Linear interpolation for very close embeddings
            return (1 - alpha) * embed1 + alpha * embed2
        else:
            # Spherical interpolation
            return (torch.sin((1 - alpha) * omega) / sin_omega).unsqueeze(-1) * embed1 + \
                   (torch.sin(alpha * omega) / sin_omega).unsqueeze(-1) * embed2
    
    def augment_prompt(self, prompt: str) -> str:
        """
        Augment prompt with 3D-specific keywords for better generation
        
        Args:
            prompt: Original prompt
            
        Returns:
            Augmented prompt
        """
        # Add 3D-specific terms that help with generation quality
        augmentations = [
            "3d model",
            "high quality",
            "detailed",
            "professional",
            "studio lighting"
        ]
        
        # Check if prompt already contains 3D-related terms
        lower_prompt = prompt.lower()
        needs_3d = not any(term in lower_prompt for term in ["3d", "model", "mesh", "sculpture"])
        
        if needs_3d:
            # Add 3D context
            augmented = f"{prompt}, 3d model, high quality, detailed"
        else:
            augmented = f"{prompt}, high quality, detailed"
            
        return augmented
    
    def get_embedding_stats(self, text: str) -> dict:
        """
        Get statistics about text embedding for debugging
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with embedding statistics
        """
        embedding = self.encode(text)
        
        return {
            'shape': list(embedding.shape),
            'dtype': str(embedding.dtype),
            'device': str(embedding.device),
            'min': float(embedding.min()),
            'max': float(embedding.max()),
            'mean': float(embedding.mean()),
            'std': float(embedding.std()),
            'norm': float(embedding.norm())
        }