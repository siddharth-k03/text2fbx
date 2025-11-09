#!/usr/bin/env python3
"""
Test Script: Generate 3D Heart Model
Complete end-to-end test of the optimized medical pipeline
"""

import sys
import time
from pathlib import Path
import torch
from PIL import Image

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.optimized_zero123 import OptimizedZero123Generator
from src.core.medical_sdf_fusion import MedicalSDFFusion
from src.validation.clip_validator import CLIPValidator


def test_heart_generation(
    input_image_path: str,
    output_dir: str = "outputs/heart_test",
    num_views: int = 32,
    sdf_resolution: int = 256,
    sdf_iterations: int = 100
):
    """
    Complete test of heart 3D generation pipeline.
    
    Args:
        input_image_path: Path to reference heart image
        output_dir: Output directory for results
        num_views: Number of views to generate (default: 32)
        sdf_resolution: SDF grid resolution (default: 256)
        sdf_iterations: SDF optimization iterations (default: 100)
    """
    
    print("=" * 70)
    print("🫀 MEDICAL 3D PIPELINE TEST: HEART MODEL")
    print("=" * 70)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Start timer
    total_start = time.time()
    
    # ===== STAGE 1: LOAD INPUT IMAGE =====
    print("\n📷 Stage 1: Loading input image...")
    try:
        reference_image = Image.open(input_image_path).convert('RGB')
        print(f"✓ Loaded image: {input_image_path}")
        print(f"  Size: {reference_image.size}")
    except Exception as e:
        print(f"✗ Error loading image: {e}")
        return None
    
    # ===== STAGE 2: GENERATE VIEWS =====
    print("\n🔄 Stage 2: Generating multi-view images...")
    print(f"  Views: {num_views}")
    print(f"  Elevations: [0°, 15°, 30°]")
    
    stage2_start = time.time()
    
    try:
        generator = OptimizedZero123Generator(
            model_path="models/zero123-xl",
            batch_size=4
        )
        
        views = generator.generate_medical_views(
            reference_image=reference_image,
            num_views=num_views,
            elevation_angles=[0, 15, 30],
            image_size=512,
            num_inference_steps=35,
            guidance_scale=4.0
        )
        
        # Save views
        generator.save_views(views, f"{output_dir}/views")
        
        stage2_time = time.time() - stage2_start
        print(f"✓ Generated {len(views)} views in {stage2_time:.1f}s")
        
    except Exception as e:
        print(f"✗ Error generating views: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # ===== STAGE 3: VALIDATE VIEWS =====
    print("\n✅ Stage 3: Validating with CLIP...")
    
    stage3_start = time.time()
    
    try:
        validator = CLIPValidator()
        
        prompts = [
            "highly detailed anatomical illustration of a human heart",
            "medical diagram of a heart with chambers and vessels",
            "3D rendering of a realistic human heart",
            "anatomically accurate heart model"
        ]
        
        validation_results = validator.validate_views(views, prompts, sample_size=8)
        
        stage3_time = time.time() - stage3_start
        print(f"✓ Validation complete in {stage3_time:.1f}s")
        
    except Exception as e:
        print(f"⚠ Validation error (non-fatal): {e}")
        validation_results = {'overall_score': 0.0, 'passed': False}
    
    # ===== STAGE 4: SDF FUSION =====
    print(f"\n🧊 Stage 4: Fusing to {sdf_resolution}³ SDF...")
    print(f"  Iterations: {sdf_iterations}")
    print(f"  Method: Progressive fusion")
    
    stage4_start = time.time()
    
    try:
        fusion = MedicalSDFFusion(
            device="cuda",
            resolution=sdf_resolution,
            use_progressive=True
        )
        
        sdf = fusion.fuse_multiview_to_sdf(
            views=views,
            iterations=sdf_iterations,
            learning_rate=0.01
        )
        
        # Save SDF
        torch.save(sdf, f"{output_dir}/heart_sdf.pt")
        print(f"✓ Saved SDF to {output_dir}/heart_sdf.pt")
        
        stage4_time = time.time() - stage4_start
        print(f"✓ SDF fusion complete in {stage4_time:.1f}s")
        
    except Exception as e:
        print(f"✗ Error in SDF fusion: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # ===== STAGE 5: EXTRACT MESH =====
    print("\n🔺 Stage 5: Extracting mesh...")
    
    stage5_start = time.time()
    
    try:
        mesh_data = fusion.extract_mesh(sdf)
        
        if mesh_data:
            # Save as OBJ
            obj_path = f"{output_dir}/heart.obj"
            save_obj(obj_path, mesh_data)
            print(f"✓ Saved mesh to {obj_path}")
            
            stage5_time = time.time() - stage5_start
            print(f"✓ Mesh extraction complete in {stage5_time:.1f}s")
        else:
            print("⚠ Mesh extraction skipped (dependencies missing)")
            stage5_time = 0
            
    except Exception as e:
        print(f"⚠ Mesh extraction error (non-fatal): {e}")
        stage5_time = 0
    
    # ===== FINAL SUMMARY =====
    total_time = time.time() - total_start
    
    print("\n" + "=" * 70)
    print("📊 GENERATION COMPLETE - SUMMARY")
    print("=" * 70)
    print(f"Total time: {total_time:.1f}s")
    print(f"  Stage 1 (Load): ~0.1s")
    print(f"  Stage 2 (Views): {stage2_time:.1f}s")
    print(f"  Stage 3 (Validation): {stage3_time:.1f}s")
    print(f"  Stage 4 (SDF Fusion): {stage4_time:.1f}s")
    print(f"  Stage 5 (Mesh): {stage5_time:.1f}s")
    print(f"\nCLIP Score: {validation_results['overall_score']:.3f}")
    print(f"Status: {'✓ PASSED' if validation_results['passed'] else '✗ FAILED'}")
    print(f"\nOutputs saved to: {output_dir}/")
    print("=" * 70)
    
    return {
        'views': views,
        'sdf': sdf,
        'validation': validation_results,
        'timings': {
            'total': total_time,
            'views': stage2_time,
            'validation': stage3_time,
            'sdf': stage4_time,
            'mesh': stage5_time
        }
    }


def save_obj(filepath: str, mesh_data: dict):
    """Save mesh as OBJ file"""
    vertices = mesh_data['vertices']
    faces = mesh_data['faces']
    
    with open(filepath, 'w') as f:
        f.write("# Heart 3D Model\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Faces: {len(faces)}\n\n")
        
        # Write vertices
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        
        # Write faces (OBJ is 1-indexed)
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test heart 3D generation")
    parser.add_argument("image", help="Input heart image path")
    parser.add_argument("--views", type=int, default=32, help="Number of views (default: 32)")
    parser.add_argument("--resolution", type=int, default=256, help="SDF resolution (default: 256)")
    parser.add_argument("--iterations", type=int, default=100, help="SDF iterations (default: 100)")
    parser.add_argument("--output", default="outputs/heart_test", help="Output directory")
    
    args = parser.parse_args()
    
    # Run test
    result = test_heart_generation(
        input_image_path=args.image,
        output_dir=args.output,
        num_views=args.views,
        sdf_resolution=args.resolution,
        sdf_iterations=args.iterations
    )
    
    if result:
        print("\n✓ Test completed successfully!")
    else:
        print("\n✗ Test failed!")
        sys.exit(1)
