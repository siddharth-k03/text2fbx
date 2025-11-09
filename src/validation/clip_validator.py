"""
CLIP-based Validation for Medical 3D Models
"""

import torch
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
from typing import List, Dict
import numpy as np


class CLIPValidator:
    """Validate generated views using CLIP similarity"""
    
    def __init__(self, device: str = None):
        # Auto-detect device if not specified
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        print(f"Using device: {device}")
        
        print("Loading CLIP model for validation...")
        self.model = CLIPModel.from_pretrained(
            "openai/clip-vit-base-patch32"
        ).to(device)
        
        self.processor = CLIPProcessor.from_pretrained(
            "openai/clip-vit-base-patch32"
        )
        
        print("✓ CLIP validator ready")
    
    def validate_views(
        self,
        views: List[Dict],
        prompts: List[str],
        sample_size: int = 8
    ) -> Dict:
        """
        Validate generated views against text prompts.
        
        Args:
            views: List of generated view dicts
            prompts: List of clinical description prompts
            sample_size: Number of views to sample (default: 8)
            
        Returns:
            Dict with scores and pass/fail status
        """
        
        # Sample views evenly
        if len(views) > sample_size:
            indices = np.linspace(0, len(views) - 1, sample_size, dtype=int)
            sampled_views = [views[i] for i in indices]
        else:
            sampled_views = views
        
        images = [v['image'] for v in sampled_views]
        
        print(f"\nValidating {len(images)} views against {len(prompts)} prompts...")
        
        scores = []
        for prompt in prompts:
            # Prepare inputs
            inputs = self.processor(
                text=[prompt],
                images=images,
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                text_embeds = outputs.text_embeds
                image_embeds = outputs.image_embeds
                
                # Normalize
                text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
                image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
                
                # Compute similarity
                similarity = torch.matmul(text_embeds, image_embeds.T)
                
                # Scale to [0, 1]
                scaled_scores = (similarity + 1) / 2
                avg_score = scaled_scores.mean().item()
                
                scores.append(avg_score)
                print(f"  '{prompt[:50]}...': {avg_score:.3f}")
        
        # Overall results
        overall_score = np.mean(scores)
        passed = overall_score >= 0.70  # 70% threshold for medical
        
        result = {
            'overall_score': overall_score,
            'individual_scores': scores,
            'prompts': prompts,
            'passed': passed,
            'threshold': 0.70
        }
        
        print(f"\n{'✓' if passed else '✗'} Overall Score: {overall_score:.3f} (threshold: 0.70)")
        
        return result


if __name__ == "__main__":
    print("Testing CLIPValidator...")
    
    # Create dummy views
    dummy_views = [{'image': Image.new('RGB', (512, 512), color='red')} for _ in range(8)]
    prompts = ["a red square", "a medical illustration"]
    
    validator = CLIPValidator()
    results = validator.validate_views(dummy_views, prompts)
    
    print(f"\n✓ Test complete! Score: {results['overall_score']:.3f}")
