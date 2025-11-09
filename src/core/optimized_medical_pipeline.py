"""
Optimized Medical 3D Generation Pipeline
Integrates Zero123 multi-view generation, progressive SDF fusion, CLIP validation
"""

import torch
import time
import sys
from pathlib import Path
from PIL import Image
from typing import List, Dict, Optional
import traceback
import logging

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.models.optimized_zero123 import OptimizedZero123Generator
from src.core.medical_sdf_fusion import MedicalSDFFusion
from src.validation.clip_validator import CLIPValidator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class OptimizedMedicalPipeline:
    """
    Complete optimized pipeline for medical 3D generation:
    - Multi-view generation with Zero123 (batched, DDIM)
    - Multi-scale SDF fusion (64³→128³→256³)
    - CLIP validation
    - Error recovery and monitoring
    """
    
    def __init__(
        self,
        model_path: str = "models/zero123-xl",
        device: str = None,
        batch_size: int = 4,
        use_multiscale: bool = True,
        max_retries: int = 3
    ):
        """
        Initialize the optimized pipeline
        
        Args:
            model_path: Path to Zero123 model
            device: Device to use (auto-detected if None)
            batch_size: Batch size for view generation
            use_multiscale: Use multi-scale SDF fusion
            max_retries: Maximum retry attempts on failure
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
        self.max_retries = max_retries
        
        logger.info(f"Initializing Optimized Medical Pipeline on {device}")
        
        # Initialize components
        try:
            logger.info("Loading Zero123 generator...")
            self.generator = OptimizedZero123Generator(
                model_path=model_path,
                device=device,
                batch_size=batch_size
            )
            
            logger.info("Loading SDF fusion...")
            self.fusion = MedicalSDFFusion(
                device=device,
                resolution=256,
                use_multiscale=use_multiscale
            )
            
            logger.info("Loading CLIP validator...")
            self.validator = CLIPValidator(device=device)
            
            logger.info("✓ Pipeline ready!")
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            raise
    
    def generate(
        self,
        reference_image: Image.Image,
        prompts: Optional[List[str]] = None,
        num_views: int = 32,
        num_inference_steps: int = 35,
        sdf_iterations: int = 100,
        validate: bool = True,
        save_views: bool = False,
        output_dir: str = "outputs"
    ) -> Dict:
        """
        Generate 3D model from reference image
        
        Args:
            reference_image: Input medical image
            prompts: Validation prompts (default: medical heart prompts)
            num_views: Number of views to generate
            num_inference_steps: Diffusion steps
            sdf_iterations: SDF optimization iterations
            validate: Run CLIP validation
            save_views: Save intermediate views
            output_dir: Output directory
            
        Returns:
            Dict with mesh, metrics, and timing info
        """
        
        if prompts is None:
            prompts = [
                "anatomical heart with chambers and vessels",
                "medical illustration of human heart",
                "detailed 3D model of cardiac structure"
            ]
        
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Generation attempt {attempt + 1}/{self.max_retries}")
                
                result = self._generate_internal(
                    reference_image=reference_image,
                    prompts=prompts,
                    num_views=num_views,
                    num_inference_steps=num_inference_steps,
                    sdf_iterations=sdf_iterations,
                    validate=validate,
                    save_views=save_views,
                    output_dir=output_dir
                )
                
                # Validate result
                if self._validate_result(result):
                    logger.info(f"✓ Generation successful on attempt {attempt + 1}")
                    return result
                else:
                    logger.warning(f"Validation failed on attempt {attempt + 1}")
                    
            except torch.cuda.OutOfMemoryError:
                logger.error("OOM error, clearing cache and retrying...")
                torch.cuda.empty_cache()
                # Reduce batch size for retry
                if hasattr(self.generator, 'batch_size'):
                    self.generator.batch_size = max(1, self.generator.batch_size // 2)
                    logger.info(f"Reduced batch size to {self.generator.batch_size}")
                
            except Exception as e:
                logger.error(f"Generation failed: {e}")
                traceback.print_exc()
        
        logger.error("All retry attempts failed")
        return None
    
    def _generate_internal(
        self,
        reference_image: Image.Image,
        prompts: List[str],
        num_views: int,
        num_inference_steps: int,
        sdf_iterations: int,
        validate: bool,
        save_views: bool,
        output_dir: str
    ) -> Dict:
        """Internal generation with timing"""
        
        total_start = time.time()
        timings = {}
        
        # Stage 1: Multi-view generation
        logger.info("\n" + "="*60)
        logger.info("STAGE 1: Multi-View Generation")
        logger.info("="*60)
        
        stage1_start = time.time()
        views = self.generator.generate_medical_views(
            reference_image=reference_image,
            num_views=num_views,
            elevation_angles=[0, 15, 30],
            num_inference_steps=num_inference_steps
        )
        timings['view_generation'] = time.time() - stage1_start
        logger.info(f"✓ Generated {len(views)} views in {timings['view_generation']:.2f}s")
        
        # Optionally save views
        if save_views:
            self.generator.save_views(views, output_dir=f"{output_dir}/views")
        
        # Stage 2: CLIP Validation (optional)
        validation_result = None
        if validate:
            logger.info("\n" + "="*60)
            logger.info("STAGE 2: CLIP Validation")
            logger.info("="*60)
            
            stage2_start = time.time()
            validation_result = self.validator.validate_views(views, prompts, sample_size=8)
            timings['validation'] = time.time() - stage2_start
            logger.info(f"✓ Validation complete in {timings['validation']:.2f}s")
        
        # Stage 3: SDF Fusion
        logger.info("\n" + "="*60)
        logger.info("STAGE 3: Multi-Scale SDF Fusion")
        logger.info("="*60)
        
        stage3_start = time.time()
        sdf = self.fusion.fuse_multiview_to_sdf(
            views=views,
            iterations=sdf_iterations
        )
        timings['sdf_fusion'] = time.time() - stage3_start
        logger.info(f"✓ SDF fusion complete in {timings['sdf_fusion']:.2f}s")
        
        # Stage 4: Mesh Extraction
        logger.info("\n" + "="*60)
        logger.info("STAGE 4: Mesh Extraction")
        logger.info("="*60)
        
        stage4_start = time.time()
        mesh = self.fusion.extract_mesh(sdf)
        timings['mesh_extraction'] = time.time() - stage4_start
        logger.info(f"✓ Mesh extracted in {timings['mesh_extraction']:.2f}s")
        
        # Total time
        timings['total'] = time.time() - total_start
        
        # Summary
        logger.info("\n" + "="*60)
        logger.info("PIPELINE COMPLETE")
        logger.info("="*60)
        logger.info(f"Total time: {timings['total']:.2f}s")
        logger.info(f"  - View generation: {timings['view_generation']:.2f}s ({timings['view_generation']/timings['total']*100:.1f}%)")
        if validate:
            logger.info(f"  - Validation: {timings['validation']:.2f}s ({timings['validation']/timings['total']*100:.1f}%)")
        logger.info(f"  - SDF fusion: {timings['sdf_fusion']:.2f}s ({timings['sdf_fusion']/timings['total']*100:.1f}%)")
        logger.info(f"  - Mesh extraction: {timings['mesh_extraction']:.2f}s ({timings['mesh_extraction']/timings['total']*100:.1f}%)")
        
        if mesh:
            logger.info(f"Mesh stats: {len(mesh['vertices'])} vertices, {len(mesh['faces'])} faces")
        
        if validation_result:
            logger.info(f"CLIP score: {validation_result['overall_score']:.3f} ({'PASS' if validation_result['passed'] else 'FAIL'})")
        
        return {
            'mesh': mesh,
            'sdf': sdf,
            'views': views,
            'validation': validation_result,
            'timings': timings,
            'success': True
        }
    
    def _validate_result(self, result: Dict) -> bool:
        """Validate generation result"""
        if result is None:
            return False
        
        # Check mesh exists
        if result.get('mesh') is None:
            logger.error("Validation failed: No mesh generated")
            return False
        
        # Check mesh has vertices
        if len(result['mesh']['vertices']) == 0:
            logger.error("Validation failed: Empty mesh")
            return False
        
        # Check CLIP validation if performed
        if result.get('validation') is not None:
            if not result['validation']['passed']:
                logger.warning("CLIP validation score below threshold")
                # Don't fail on CLIP - just warn
        
        return True
    
    def export_mesh(self, mesh: Dict, filepath: str):
        """Export mesh to OBJ file"""
        logger.info(f"Exporting mesh to {filepath}...")
        
        with open(filepath, 'w') as f:
            # Write vertices
            for v in mesh['vertices']:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")
            
            # Write faces (OBJ uses 1-indexed)
            for face in mesh['faces']:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
        
        logger.info(f"✓ Mesh exported to {filepath}")


if __name__ == "__main__":
    # Quick test
    logger.info("Testing Optimized Medical Pipeline...")
    
    # Create dummy image
    test_img = Image.new('RGB', (512, 512), color='red')
    
    # Initialize pipeline
    pipeline = OptimizedMedicalPipeline(batch_size=2)
    
    # Generate (small test)
    result = pipeline.generate(
        reference_image=test_img,
        num_views=8,
        num_inference_steps=20,
        sdf_iterations=20,
        validate=True
    )
    
    if result and result['success']:
        logger.info("\n✓ Pipeline test complete!")
        logger.info(f"Total time: {result['timings']['total']:.2f}s")
    else:
        logger.error("\n✗ Pipeline test failed")
