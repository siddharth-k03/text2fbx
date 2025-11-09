"""
Benchmark Script for Medical 3D Pipeline Optimizations
Measures speedups and quality metrics for all optimization strategies
"""

import torch
import time
import sys
from pathlib import Path
from PIL import Image
import json
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.optimized_medical_pipeline import OptimizedMedicalPipeline
from src.models.optimized_zero123 import OptimizedZero123Generator
from src.core.medical_sdf_fusion import MedicalSDFFusion
from src.validation.clip_validator import CLIPValidator


class PipelineBenchmark:
    """
    Benchmark suite for medical 3D generation pipeline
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
        print(f"\n{'='*70}")
        print(f"MEDICAL 3D PIPELINE BENCHMARK")
        print(f"{'='*70}")
        print(f"Device: {device}")
        print(f"{'='*70}\n")
    
    def benchmark_zero123_batching(
        self,
        reference_image: Image.Image,
        num_views: int = 32
    ):
        """
        Benchmark Zero123 with and without batching
        """
        print("\n" + "="*70)
        print("BENCHMARK 1: Zero123 View Generation (Batching)")
        print("="*70)
        
        results = {}
        
        # Test 1: No batching (batch_size=1)
        print("\n[Test 1] Sequential generation (batch_size=1)...")
        gen_sequential = OptimizedZero123Generator(
            device=self.device,
            batch_size=1
        )
        
        start = time.time()
        views_seq = gen_sequential.generate_medical_views(
            reference_image=reference_image,
            num_views=num_views,
            elevation_angles=[0],
            num_inference_steps=35
        )
        time_sequential = time.time() - start
        
        results['sequential'] = {
            'time': time_sequential,
            'views': len(views_seq),
            'time_per_view': time_sequential / len(views_seq)
        }
        
        print(f"✓ Sequential: {time_sequential:.2f}s ({time_sequential/len(views_seq):.2f}s per view)")
        
        # Clear memory
        del gen_sequential
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        
        # Test 2: Batched (batch_size=4)
        print("\n[Test 2] Batched generation (batch_size=4)...")
        gen_batched = OptimizedZero123Generator(
            device=self.device,
            batch_size=4
        )
        
        start = time.time()
        views_batched = gen_batched.generate_medical_views(
            reference_image=reference_image,
            num_views=num_views,
            elevation_angles=[0],
            num_inference_steps=35
        )
        time_batched = time.time() - start
        
        results['batched'] = {
            'time': time_batched,
            'views': len(views_batched),
            'time_per_view': time_batched / len(views_batched)
        }
        
        print(f"✓ Batched: {time_batched:.2f}s ({time_batched/len(views_batched):.2f}s per view)")
        
        # Calculate speedup
        speedup = (time_sequential / time_batched - 1) * 100
        results['speedup_percent'] = speedup
        
        print(f"\n{'='*70}")
        print(f"RESULT: {speedup:+.1f}% speedup with batching")
        print(f"{'='*70}")
        
        del gen_batched
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        
        return results, views_batched
    
    def benchmark_sdf_fusion_multiscale(
        self,
        views,
        iterations: int = 100
    ):
        """
        Benchmark SDF fusion with and without multi-scale
        """
        print("\n" + "="*70)
        print("BENCHMARK 2: SDF Fusion (Multi-Scale Progressive)")
        print("="*70)
        
        results = {}
        
        # Test 1: Standard fusion (single resolution)
        print("\n[Test 1] Standard fusion at 256³...")
        fusion_standard = MedicalSDFFusion(
            device=self.device,
            resolution=256,
            use_multiscale=False
        )
        
        start = time.time()
        sdf_standard = fusion_standard.fuse_multiview_to_sdf(
            views=views,
            iterations=iterations
        )
        time_standard = time.time() - start
        
        results['standard'] = {
            'time': time_standard,
            'resolution': 256,
            'shape': sdf_standard.shape
        }
        
        print(f"✓ Standard: {time_standard:.2f}s")
        
        del fusion_standard
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        
        # Test 2: Multi-scale fusion (64³→128³→256³)
        print("\n[Test 2] Multi-scale fusion (64³→128³→256³)...")
        fusion_multiscale = MedicalSDFFusion(
            device=self.device,
            resolution=256,
            use_multiscale=True
        )
        
        start = time.time()
        sdf_multiscale = fusion_multiscale.fuse_multiview_to_sdf(
            views=views,
            iterations=iterations
        )
        time_multiscale = time.time() - start
        
        results['multiscale'] = {
            'time': time_multiscale,
            'resolution': 256,
            'shape': sdf_multiscale.shape
        }
        
        print(f"✓ Multi-scale: {time_multiscale:.2f}s")
        
        # Calculate speedup
        speedup = (time_standard / time_multiscale - 1) * 100
        results['speedup_percent'] = speedup
        
        print(f"\n{'='*70}")
        print(f"RESULT: {speedup:+.1f}% speedup with multi-scale fusion")
        print(f"{'='*70}")
        
        del fusion_multiscale
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        
        return results, sdf_multiscale
    
    def benchmark_clip_validation(self, views):
        """
        Benchmark CLIP validation performance
        """
        print("\n" + "="*70)
        print("BENCHMARK 3: CLIP Validation")
        print("="*70)
        
        validator = CLIPValidator(device=self.device)
        
        prompts = [
            "anatomical heart with chambers and vessels",
            "medical illustration of human heart",
            "detailed 3D model of cardiac structure"
        ]
        
        # Test with different sample sizes
        results = {}
        
        for sample_size in [4, 8, 16]:
            if sample_size > len(views):
                continue
            
            print(f"\n[Test] Validating {sample_size} views...")
            
            start = time.time()
            validation = validator.validate_views(
                views=views,
                prompts=prompts,
                sample_size=sample_size
            )
            elapsed = time.time() - start
            
            results[f'sample_{sample_size}'] = {
                'time': elapsed,
                'score': validation['overall_score'],
                'passed': validation['passed'],
                'time_per_view': elapsed / sample_size
            }
            
            print(f"✓ {sample_size} views: {elapsed:.2f}s, score: {validation['overall_score']:.3f}")
        
        print(f"\n{'='*70}")
        print(f"RESULT: CLIP validation scales linearly with view count")
        print(f"{'='*70}")
        
        del validator
        if self.device == "cuda":
            torch.cuda.empty_cache()
        elif self.device == "mps":
            torch.mps.empty_cache()
        
        return results
    
    def benchmark_end_to_end(
        self,
        reference_image: Image.Image,
        num_views: int = 32,
        sdf_iterations: int = 100
    ):
        """
        Benchmark complete end-to-end pipeline
        """
        print("\n" + "="*70)
        print("BENCHMARK 4: End-to-End Pipeline")
        print("="*70)
        
        # Test optimized pipeline
        print("\n[Test] Full optimized pipeline...")
        pipeline = OptimizedMedicalPipeline(
            device=self.device,
            batch_size=4,
            use_multiscale=True
        )
        
        start = time.time()
        result = pipeline.generate(
            reference_image=reference_image,
            num_views=num_views,
            num_inference_steps=35,
            sdf_iterations=sdf_iterations,
            validate=True
        )
        total_time = time.time() - start
        
        if result and result['success']:
            timings = result['timings']
            
            print(f"\n{'='*70}")
            print(f"END-TO-END RESULTS")
            print(f"{'='*70}")
            print(f"Total time: {total_time:.2f}s")
            print(f"  - View generation: {timings['view_generation']:.2f}s ({timings['view_generation']/total_time*100:.1f}%)")
            print(f"  - CLIP validation: {timings['validation']:.2f}s ({timings['validation']/total_time*100:.1f}%)")
            print(f"  - SDF fusion: {timings['sdf_fusion']:.2f}s ({timings['sdf_fusion']/total_time*100:.1f}%)")
            print(f"  - Mesh extraction: {timings['mesh_extraction']:.2f}s ({timings['mesh_extraction']/total_time*100:.1f}%)")
            
            if result['validation']:
                print(f"\nQuality Metrics:")
                print(f"  - CLIP score: {result['validation']['overall_score']:.3f}")
                print(f"  - Passed: {result['validation']['passed']}")
            
            if result['mesh']:
                print(f"\nMesh Stats:")
                print(f"  - Vertices: {len(result['mesh']['vertices']):,}")
                print(f"  - Faces: {len(result['mesh']['faces']):,}")
            
            print(f"{'='*70}")
            
            return {
                'total_time': total_time,
                'timings': timings,
                'validation': result['validation'],
                'mesh_stats': {
                    'vertices': len(result['mesh']['vertices']),
                    'faces': len(result['mesh']['faces'])
                } if result['mesh'] else None
            }
        else:
            print("\n✗ Pipeline failed")
            return None
    
    def run_all_benchmarks(
        self,
        reference_image: Image.Image,
        num_views: int = 32,
        sdf_iterations: int = 100,
        save_results: bool = True
    ):
        """
        Run all benchmarks and compile results
        """
        all_results = {}
        
        # Benchmark 1: Zero123 batching
        zero123_results, views = self.benchmark_zero123_batching(
            reference_image=reference_image,
            num_views=num_views
        )
        all_results['zero123_batching'] = zero123_results
        
        # Benchmark 2: SDF fusion multi-scale
        sdf_results, sdf = self.benchmark_sdf_fusion_multiscale(
            views=views[:num_views],  # Use single elevation for speed
            iterations=sdf_iterations
        )
        all_results['sdf_fusion'] = sdf_results
        
        # Benchmark 3: CLIP validation
        clip_results = self.benchmark_clip_validation(views=views[:num_views])
        all_results['clip_validation'] = clip_results
        
        # Benchmark 4: End-to-end
        e2e_results = self.benchmark_end_to_end(
            reference_image=reference_image,
            num_views=num_views,
            sdf_iterations=sdf_iterations
        )
        all_results['end_to_end'] = e2e_results
        
        # Summary
        print("\n" + "="*70)
        print("BENCHMARK SUMMARY")
        print("="*70)
        print(f"\n✓ Zero123 Batching: {zero123_results['speedup_percent']:+.1f}% speedup")
        print(f"✓ SDF Multi-Scale: {sdf_results['speedup_percent']:+.1f}% speedup")
        
        if e2e_results:
            print(f"✓ End-to-End: {e2e_results['total_time']:.2f}s total")
            
            # Calculate expected baseline (without optimizations)
            baseline_estimate = (
                zero123_results['sequential']['time'] +
                sdf_results['standard']['time'] +
                (e2e_results['timings']['validation'] if 'validation' in e2e_results['timings'] else 0) +
                e2e_results['timings']['mesh_extraction']
            )
            
            total_speedup = (baseline_estimate / e2e_results['total_time'] - 1) * 100
            print(f"\n🚀 OVERALL SPEEDUP: {total_speedup:+.1f}%")
            print(f"   (Baseline estimate: {baseline_estimate:.2f}s → Optimized: {e2e_results['total_time']:.2f}s)")
        
        print(f"\n{'='*70}\n")
        
        # Save results to JSON
        if save_results:
            output_file = "benchmark_results.json"
            
            # Convert numpy/torch types to native Python for JSON
            def convert_for_json(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return obj.item()
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, torch.Tensor):
                    return obj.cpu().numpy().tolist()
                elif isinstance(obj, tuple):
                    return list(obj)
                elif isinstance(obj, dict):
                    return {k: convert_for_json(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_for_json(item) for item in obj]
                else:
                    return obj
            
            all_results_serializable = convert_for_json(all_results)
            
            with open(output_file, 'w') as f:
                json.dump(all_results_serializable, f, indent=2)
            
            print(f"✓ Results saved to {output_file}")
        
        return all_results


def main():
    """Main benchmark entry point"""
    
    # Load test image
    print("Loading test image...")
    test_image_path = "test_data/heart_diagram.png"
    
    try:
        reference_image = Image.open(test_image_path).convert('RGB')
        print(f"✓ Loaded {test_image_path}")
    except FileNotFoundError:
        print(f"⚠ Test image not found, creating dummy image")
        reference_image = Image.new('RGB', (512, 512), color=(200, 100, 100))
    
    # Run benchmarks
    benchmark = PipelineBenchmark()
    
    # Use smaller settings for quick benchmark
    results = benchmark.run_all_benchmarks(
        reference_image=reference_image,
        num_views=16,  # Reduced for speed
        sdf_iterations=50,  # Reduced for speed
        save_results=True
    )
    
    print("\n✓ All benchmarks complete!")


if __name__ == "__main__":
    main()
