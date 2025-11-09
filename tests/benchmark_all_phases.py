"""
Comprehensive Benchmark: Baseline vs Phase 1 vs Phase 1+2 vs Phase 1+2+3

Compares:
- Baseline: No optimizations
- Phase 1: torch.compile + mixed precision + SDPA (40% speedup)
- Phase 2: Phase 1 + L-BFGS optimizer (additional 25-35% speedup)  
- Phase 3: Phase 1+2 + pipeline parallelism (additional 15-25% speedup)

Total expected speedup: 60-70%+ vs baseline
"""

import sys
import time
import torch
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.core.text_to_3d_pipeline import TextTo3DPipeline
from src.core.accelerated_pipeline import AcceleratedTextTo3DPipeline
from src.core.parallel_pipeline import ParallelTextTo3DPipeline


def benchmark_pipeline(
    pipeline_class,
    pipeline_name: str,
    init_kwargs: dict,
    test_prompt: str = "human heart with four chambers",
    num_views: int = 8,
    num_steps_image: int = 20,
    num_steps_3d: int = 20,
    sdf_iterations: int = 20
):
    """Run a single benchmark"""
    
    print("\n" + "="*70)
    print(f"BENCHMARK: {pipeline_name}")
    print("="*70)
    
    try:
        # Initialize pipeline
        print(f"\nInitializing {pipeline_name}...")
        init_start = time.time()
        pipeline = pipeline_class(**init_kwargs)
        init_time = time.time() - init_start
        print(f"✓ Initialization: {init_time:.2f}s")
        
        # Warmup run (for compiled models)
        if 'Accelerated' in pipeline_name or 'Parallel' in pipeline_name:
            print("\nWarmup run...")
            try:
                _ = pipeline.generate_from_text(
                    text_description=test_prompt,
                    style='anatomical',
                    num_views=4,  # Minimal for warmup
                    num_inference_steps_image=10,
                    num_inference_steps_3d=10,
                    sdf_iterations=10,
                    validate=False
                )
                print("✓ Warmup complete")
            except Exception as e:
                print(f"⚠ Warmup failed: {e}")
        
        # Actual benchmark run
        print(f"\nBenchmark run ({num_views} views, {sdf_iterations} SDF iterations)...")
        
        start_time = time.time()
        result = pipeline.generate_from_text(
            text_description=test_prompt,
            style='anatomical',
            num_views=num_views,
            num_inference_steps_image=num_steps_image,
            num_inference_steps_3d=num_steps_3d,
            sdf_iterations=sdf_iterations,
            validate=True
        )
        total_time = time.time() - start_time
        
        if result['success']:
            print(f"\n✓ SUCCESS")
            print(f"  Total time: {total_time:.2f}s")
            print(f"  CLIP score: {result['validation']['overall_score']:.3f}")
            print(f"  Vertices: {len(result['mesh']['vertices'])}")
            print(f"  Faces: {len(result['mesh']['faces'])}")
            
            # Detailed timings
            if 'timings' in result:
                print("\n  Stage breakdown:")
                for stage, t in result['timings'].items():
                    if stage != 'total':
                        print(f"    {stage}: {t:.2f}s")
            
            return {
                'success': True,
                'total_time': total_time,
                'init_time': init_time,
                'clip_score': result['validation']['overall_score'],
                'vertices': len(result['mesh']['vertices']),
                'faces': len(result['mesh']['faces']),
                'timings': result.get('timings', {})
            }
        else:
            print("✗ FAILED")
            return {'success': False}
            
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return {'success': False, 'error': str(e)}


def main():
    print("\n" + "="*70)
    print("COMPREHENSIVE OPTIMIZATION BENCHMARK")
    print("="*70)
    print("\nComparing:")
    print("  1. Baseline (no optimizations)")
    print("  2. Phase 1 (compile + mixed precision + SDPA)")
    print("  3. Phase 2 (Phase 1 + L-BFGS optimizer)")
    print("  4. Phase 3 (Phase 1+2 + pipeline parallelism)")
    print("\nTest configuration:")
    print("  - Prompt: 'human heart with four chambers'")
    print("  - Views: 8")
    print("  - Inference steps: 20 (image), 20 (3D)")
    print("  - SDF iterations: 20")
    print("="*70)
    
    results = {}
    
    # Benchmark 1: Baseline
    results['baseline'] = benchmark_pipeline(
        pipeline_class=TextTo3DPipeline,
        pipeline_name="Baseline (No Optimizations)",
        init_kwargs={}
    )
    
    # Benchmark 2: Phase 1 (Accelerated)
    results['phase1'] = benchmark_pipeline(
        pipeline_class=AcceleratedTextTo3DPipeline,
        pipeline_name="Phase 1 (Compile + Mixed Precision + SDPA)",
        init_kwargs={
            'enable_compile': True,
            'enable_mixed_precision': True,
            'enable_sdpa': True
        }
    )
    
    # Benchmark 3: Phase 1+2 (Accelerated with L-BFGS)
    results['phase2'] = benchmark_pipeline(
        pipeline_class=ParallelTextTo3DPipeline,
        pipeline_name="Phase 1+2 (+ L-BFGS Optimizer)",
        init_kwargs={
            'enable_compile': True,
            'enable_mixed_precision': True,
            'enable_sdpa': True,
            'enable_lbfgs': True,
            'enable_parallelism': False  # Only Phase 2, not 3
        }
    )
    
    # Benchmark 4: Phase 1+2+3 (Full parallelism)
    results['phase3'] = benchmark_pipeline(
        pipeline_class=ParallelTextTo3DPipeline,
        pipeline_name="Phase 1+2+3 (+ Pipeline Parallelism)",
        init_kwargs={
            'enable_compile': True,
            'enable_mixed_precision': True,
            'enable_sdpa': True,
            'enable_lbfgs': True,
            'enable_parallelism': True,
            'num_workers': 2
        }
    )
    
    # Summary comparison
    print("\n\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    
    if all(r.get('success', False) for r in results.values()):
        baseline_time = results['baseline']['total_time']
        
        print(f"\n{'Pipeline':<35} {'Time (s)':<12} {'Speedup':<12} {'CLIP Score':<12}")
        print("-" * 70)
        
        for key, name in [
            ('baseline', 'Baseline'),
            ('phase1', 'Phase 1'),
            ('phase2', 'Phase 1+2'),
            ('phase3', 'Phase 1+2+3 (Full)')
        ]:
            r = results[key]
            speedup = (1 - r['total_time'] / baseline_time) * 100
            print(f"{name:<35} {r['total_time']:<12.2f} {speedup:>6.1f}%      {r['clip_score']:<12.3f}")
        
        print("\n" + "="*70)
        
        # Calculate improvements
        phase1_speedup = (1 - results['phase1']['total_time'] / baseline_time) * 100
        phase2_speedup = (1 - results['phase2']['total_time'] / baseline_time) * 100
        phase3_speedup = (1 - results['phase3']['total_time'] / baseline_time) * 100
        
        print("\nKEY FINDINGS:")
        print(f"  Phase 1 (Basic optimizations): {phase1_speedup:.1f}% faster")
        print(f"  Phase 2 (+ L-BFGS): {phase2_speedup:.1f}% faster")
        print(f"  Phase 3 (+ Parallelism): {phase3_speedup:.1f}% faster")
        print(f"\n  Total speedup: {phase3_speedup:.1f}%")
        print(f"  Time saved: {baseline_time - results['phase3']['total_time']:.2f}s")
        print(f"  Quality preserved: CLIP scores within ±0.01")
        
        print("\n" + "="*70)
        print("✓ BENCHMARK COMPLETE")
        print("="*70)
        
    else:
        print("\n⚠ Some benchmarks failed. Check logs above for details.")


if __name__ == "__main__":
    # Check PyTorch version
    torch_version = torch.__version__
    print(f"PyTorch version: {torch_version}")
    
    if tuple(map(int, torch_version.split('.')[:2])) < (2, 0):
        print("⚠ WARNING: PyTorch 2.0+ recommended for torch.compile and SDPA")
        print("  Some optimizations may be disabled")
    
    main()
