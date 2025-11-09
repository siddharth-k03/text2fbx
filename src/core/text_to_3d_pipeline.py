"""
Complete Text-to-3D Pipeline
Text → Image → Multi-view → 3D Mesh
"""

import torch
import time
import sys
from pathlib import Path
from PIL import Image
from typing import Optional, List, Dict
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.text_to_image_generator import MedicalTextToImageGenerator
from src.core.optimized_medical_pipeline import OptimizedMedicalPipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextTo3DPipeline:
    """
    Complete pipeline: Text description → 3D mesh
    
    Pipeline stages:
    1. Text → 2D medical image (Stable Diffusion)
    2. 2D image → Multi-view images (Zero123)
    3. Multi-view → 3D SDF (SDF Fusion)
    4. SDF → Triangle mesh (Marching Cubes)
    """
    
    def __init__(
        self,
        device: str = None,
        use_medical_checkpoint: bool = False,
        checkpoint_path: Optional[str] = None,
        batch_size: int = 4
    ):
        """
        Initialize complete text-to-3D pipeline
        
        Args:
            device: Device to use (auto-detected if None)
            use_medical_checkpoint: Use fine-tuned text-to-image model
            checkpoint_path: Path to fine-tuned checkpoint
            batch_size: Batch size for Zero123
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
        
        logger.info("="*70)
        logger.info("INITIALIZING TEXT-TO-3D PIPELINE")
        logger.info("="*70)
        logger.info(f"Device: {device}")
        
        # Stage 1: Text-to-Image generator
        logger.info("\nStage 1: Loading Text-to-Image generator...")
        self.text_to_image = MedicalTextToImageGenerator(
            device=device,
            use_medical_checkpoint=use_medical_checkpoint,
            checkpoint_path=checkpoint_path
        )
        
        # Stage 2-4: Image-to-3D pipeline (Zero123 + SDF + Mesh)
        logger.info("\nStage 2-4: Loading Image-to-3D pipeline...")
        self.image_to_3d = OptimizedMedicalPipeline(
            device=device,
            batch_size=batch_size
        )
        
        logger.info("\n" + "="*70)
        logger.info("✓ TEXT-TO-3D PIPELINE READY")
        logger.info("="*70 + "\n")
    
    def generate_from_text(
        self,
        text_description: str,
        style: str = 'anatomical',
        num_candidate_images: int = 1,
        select_best: bool = True,
        num_views: int = 32,
        num_inference_steps_image: int = 30,
        num_inference_steps_3d: int = 35,
        sdf_iterations: int = 100,
        validate: bool = True,
        save_intermediate: bool = True,
        output_dir: str = "outputs/text_to_3d"
    ) -> Dict:
        """
        Generate 3D mesh from text description
        
        Args:
            text_description: Medical structure description (e.g., "human heart")
            style: Image generation style
            num_candidate_images: Generate multiple candidates
            select_best: Auto-select best image based on CLIP
            num_views: Number of views for 3D reconstruction
            num_inference_steps_image: Steps for text-to-image
            num_inference_steps_3d: Steps for Zero123
            sdf_iterations: SDF optimization iterations
            validate: Run CLIP validation
            save_intermediate: Save intermediate images
            output_dir: Output directory
            
        Returns:
            Dict with mesh, images, metrics, timings
        """
        
        total_start = time.time()
        timings = {}
        
        logger.info("\n" + "="*70)
        logger.info(f"TEXT-TO-3D GENERATION")
        logger.info("="*70)
        logger.info(f"Description: '{text_description}'")
        logger.info(f"Style: {style}")
        logger.info("="*70 + "\n")
        
        # STAGE 1: Text → Image
        logger.info("STAGE 1: Text-to-Image Generation")
        logger.info("-"*70)
        
        stage1_start = time.time()
        
        # Generate candidate images
        candidate_images = self.text_to_image.generate_medical_image(
            text_description=text_description,
            style=style,
            num_images=num_candidate_images,
            num_inference_steps=num_inference_steps_image
        )
        
        timings['text_to_image'] = time.time() - stage1_start
        logger.info(f"✓ Generated {len(candidate_images)} candidate image(s) in {timings['text_to_image']:.2f}s")
        
        # Select best image if requested
        reference_image = candidate_images[0]
        selected_index = 0
        
        if select_best and len(candidate_images) > 1:
            logger.info("\nSelecting best candidate based on CLIP score...")
            selected_index = self._select_best_image(
                candidate_images,
                text_description
            )
            reference_image = candidate_images[selected_index]
            logger.info(f"✓ Selected image {selected_index + 1}/{len(candidate_images)}")
        
        # Save intermediate image if requested
        if save_intermediate:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            image_path = f"{output_dir}/generated_image.png"
            reference_image.save(image_path)
            logger.info(f"✓ Saved reference image to {image_path}")
        
        # STAGE 2-4: Image → 3D Mesh
        logger.info("\n" + "="*70)
        logger.info("STAGE 2-4: Image-to-3D Generation")
        logger.info("-"*70)
        
        stage2_start = time.time()
        
        result_3d = self.image_to_3d.generate(
            reference_image=reference_image,
            num_views=num_views,
            num_inference_steps=num_inference_steps_3d,
            sdf_iterations=sdf_iterations,
            validate=validate,
            save_views=save_intermediate,
            output_dir=output_dir
        )
        
        timings['image_to_3d'] = time.time() - stage2_start
        timings.update(result_3d['timings'])
        
        # Total time
        timings['total'] = time.time() - total_start
        
        # Compile final results
        result = {
            'text_description': text_description,
            'style': style,
            'reference_image': reference_image,
            'candidate_images': candidate_images,
            'selected_index': selected_index,
            'mesh': result_3d['mesh'],
            'sdf': result_3d['sdf'],
            'views': result_3d['views'],
            'validation': result_3d.get('validation'),
            'timings': timings,
            'success': result_3d['success']
        }
        
        # Print summary
        self._print_summary(result)
        
        return result
    
    def _select_best_image(
        self,
        images: List[Image.Image],
        text_description: str
    ) -> int:
        """
        Select best image from candidates based on CLIP similarity
        """
        from transformers import CLIPProcessor, CLIPModel
        
        # Load CLIP
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # Compute similarities
        inputs = processor(
            text=[text_description] * len(images),
            images=images,
            return_tensors="pt",
            padding=True
        ).to(self.device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            similarities = outputs.logits_per_image.diag()
        
        # Select best
        best_idx = similarities.argmax().item()
        best_score = similarities[best_idx].item()
        
        logger.info(f"CLIP scores: {similarities.cpu().numpy()}")
        logger.info(f"Best score: {best_score:.3f} (image {best_idx + 1})")
        
        return best_idx
    
    def _print_summary(self, result: Dict):
        """Print generation summary"""
        
        logger.info("\n" + "="*70)
        logger.info("GENERATION COMPLETE")
        logger.info("="*70)
        
        logger.info(f"\nText: '{result['text_description']}'")
        logger.info(f"Style: {result['style']}")
        
        logger.info(f"\nTiming Breakdown:")
        logger.info(f"  Text-to-Image: {result['timings']['text_to_image']:.2f}s")
        logger.info(f"  Image-to-3D: {result['timings']['image_to_3d']:.2f}s")
        logger.info(f"    - View generation: {result['timings']['view_generation']:.2f}s")
        if 'validation' in result['timings']:
            logger.info(f"    - Validation: {result['timings']['validation']:.2f}s")
        logger.info(f"    - SDF fusion: {result['timings']['sdf_fusion']:.2f}s")
        logger.info(f"    - Mesh extraction: {result['timings']['mesh_extraction']:.2f}s")
        logger.info(f"  Total: {result['timings']['total']:.2f}s")
        
        if result['mesh']:
            logger.info(f"\nMesh Statistics:")
            logger.info(f"  Vertices: {len(result['mesh']['vertices']):,}")
            logger.info(f"  Faces: {len(result['mesh']['faces']):,}")
        
        if result['validation']:
            score = result['validation']['overall_score']
            passed = result['validation']['passed']
            logger.info(f"\nValidation:")
            logger.info(f"  CLIP Score: {score:.3f}")
            logger.info(f"  Status: {'✓ PASS' if passed else '✗ FAIL'}")
        
        logger.info("\n" + "="*70 + "\n")
    
    def export_mesh(self, result: Dict, filepath: str):
        """Export generated mesh to OBJ file"""
        self.image_to_3d.export_mesh(result['mesh'], filepath)
        logger.info(f"✓ Exported mesh to {filepath}")
    
    def generate_batch(
        self,
        text_descriptions: List[str],
        **kwargs
    ) -> List[Dict]:
        """
        Generate multiple 3D models from text descriptions
        """
        results = []
        
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH TEXT-TO-3D GENERATION ({len(text_descriptions)} items)")
        logger.info(f"{'='*70}\n")
        
        for i, desc in enumerate(text_descriptions):
            logger.info(f"\n[{i+1}/{len(text_descriptions)}] Processing: '{desc}'")
            
            try:
                result = self.generate_from_text(
                    text_description=desc,
                    **kwargs
                )
                results.append(result)
                
            except Exception as e:
                logger.error(f"Failed to generate '{desc}': {e}")
                results.append({
                    'text_description': desc,
                    'success': False,
                    'error': str(e)
                })
        
        # Print batch summary
        successful = sum(1 for r in results if r.get('success', False))
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH COMPLETE: {successful}/{len(text_descriptions)} successful")
        logger.info(f"{'='*70}\n")
        
        return results


if __name__ == "__main__":
    # Test the pipeline
    logger.info("Testing Text-to-3D Pipeline...")
    
    # Initialize pipeline
    pipeline = TextTo3DPipeline()
    
    # Test description
    test_description = "human heart with four chambers"
    
    # Generate 3D model
    result = pipeline.generate_from_text(
        text_description=test_description,
        style='anatomical',
        num_views=8,  # Reduced for testing
        num_inference_steps_image=20,  # Reduced for testing
        num_inference_steps_3d=20,  # Reduced for testing
        sdf_iterations=20,  # Reduced for testing
        validate=True
    )
    
    if result['success']:
        # Export mesh
        pipeline.export_mesh(result, "test_heart_from_text.obj")
        logger.info("\n✓ Text-to-3D pipeline test complete!")
    else:
        logger.error("\n✗ Text-to-3D pipeline test failed")
