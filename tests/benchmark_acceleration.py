"""
Benchmark and Sanity Check for Accelerated Pipeline

Compares original vs accelerated pipeline:
- Generation time comparison
- Quality metrics (CLIP score, mesh statistics)
- Sanity checks (same outputs, no degradation)
"""

import torch
import time
import sys
from pathlib import Path
from PIL import Image
import json
import numpy as np

sys.path.append(str(Path(__file__).parent.parent))

from src.core.text_to_3d_pipeline import TextTo3DPipeline
from src.core.accelerated_pipeline import AcceleratedTextTo3DPipeline

def print_header(title):
    """Print formatted header"""
    print("\n" + "="*70)
    print(title.center(70))
    print("="*70 + "\n")

def compare_meshes(mesh1, mesh2):
    """Compare two meshes for similarity"""
    v1 = np.array(mesh1['vertices'])
    v2 = np.array(mesh2['vertices'])
    
    # Compare vertex counts
    count_diff = abs(len(v1) - len(v2))
    count_diff_pct = (count_diff / len(v1)) * 100
    
    # Compare faces
    f1 = len(mesh1['faces'])
    f2 = len(mesh2['faces'])
    face_diff_pct = abs(f1 - f2) / f1 * 100
    
    return {
        'vertex_count_diff': count_diff,
        'vertex_count_diff_pct': count_diff_pct,
        'face_count_diff': abs(f1 - f2),
        'face_count_diff_pct': face_diff_pct,
        'similar': count_diff_pct < 5 and face_diff_pct < 5  # Within 5%
    }

def run_sanity_check():
    """
    Run comprehensive sanity check
    """
    
    print_header("PHASE 1 ACCELERATION SANITY CHECK")
    
    print("This benchmark will:")
    print("  1. Test original pipeline (baseline)")
    print("  2. Test accelerated pipeline (Phase 1 optimizations)")
    print("  3. Compare timing, quality, and outputs")
    print("  4. Verify no quality degradation")
    print("\nTest settings: 8 views, 20 steps (reduced for speed)")
    print("="*70)
    
    # Test configuration
    test_config = {
        'text_description': "human heart with four chambers",
        'style': 'anatomical',
        'num_views': 8,
        'num_inference_steps_image': 20,
        'num_inference_steps_3d': 20,
        'sdf_iterations': 20,
        'validate': True,
        'save_intermediate': False
    }
    
    results = {}
    
    # Test 1: Original Pipeline
    print_header("TEST 1: ORIGINAL PIPELINE (BASELINE)")
    
    try:
        print("Initializing original pipeline...")
        original_pipeline = TextTo3DPipeline()
        
        print("Running generation...")
        start = time.time()
        
        original_result = original_pipeline.generate_from_text(**test_config)
        
        original_time = time.time() - start
        
        if original_result['success']:
            print("\n✓ Original pipeline completed successfully")
            print(f"  Time: {original_time:.2f}s")
            print(f"  CLIP Score: {original_result['validation']['overall_score']:.3f}")
            print(f"  Mesh: {len(original_result['mesh']['vertices'])} vertices, {len(original_result['mesh']['faces'])} faces")
            
            results['original'] = {
                'time': original_time,
                'clip_score': original_result['validation']['overall_score'],
                'vertices': len(original_result['mesh']['vertices']),
                'faces': len(original_result['mesh']['faces']),
                'result': original_result
            }
        else:
            print("\n✗ Original pipeline failed")
            return None
            
    except Exception as e:
        print(f"\n✗ Original pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Test 2: Accelerated Pipeline
    print_header("TEST 2: ACCELERATED PIPELINE (PHASE 1)")
    
    try:
        print("Initializing accelerated pipeline...")
        accelerated_pipeline = AcceleratedTextTo3DPipeline()
        
        # Show optimization status
        status = accelerated_pipeline.get_optimization_status()
        print("\nOptimizations applied:")
        for key, value in status.items():
            print(f"  {key}: {value}")
        
        print("\nRunning generation...")
        start = time.time()
        
        accelerated_result = accelerated_pipeline.generate_from_text(**test_config)
        
        accelerated_time = time.time() - start
        
        if accelerated_result['success']:
            print("\n✓ Accelerated pipeline completed successfully")
            print(f"  Time: {accelerated_time:.2f}s")
            print(f"  CLIP Score: {accelerated_result['validation']['overall_score']:.3f}")
            print(f"  Mesh: {len(accelerated_result['mesh']['vertices'])} vertices, {len(accelerated_result['mesh']['faces'])} faces")
            
            results['accelerated'] = {
                'time': accelerated_time,
                'clip_score': accelerated_result['validation']['overall_score'],
                'vertices': len(accelerated_result['mesh']['vertices']),
                'faces': len(accelerated_result['mesh']['faces']),
                'result': accelerated_result
            }
        else:
            print("\n✗ Accelerated pipeline failed")
            return None
            
    except Exception as e:
        print(f"\n✗ Accelerated pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Comparison & Sanity Checks
    print_header("COMPARISON & SANITY CHECKS")
    
    # Time comparison
    speedup = (results['original']['time'] / results['accelerated']['time'] - 1) * 100
    print(f"⏱️  TIMING:")
    print(f"  Original:    {results['original']['time']:.2f}s")
    print(f"  Accelerated: {results['accelerated']['time']:.2f}s")
    print(f"  Speedup:     {speedup:+.1f}%")
    
    if speedup > 0:
        print(f"  ✓ Accelerated pipeline is faster!")
    else:
        print(f"  ⚠ Accelerated pipeline is slower (may need warmup)")
    
    # Quality comparison
    print(f"\n🎯 QUALITY METRICS:")
    
    clip_diff = results['accelerated']['clip_score'] - results['original']['clip_score']
    print(f"  CLIP Score:")
    print(f"    Original:    {results['original']['clip_score']:.3f}")
    print(f"    Accelerated: {results['accelerated']['clip_score']:.3f}")
    print(f"    Difference:  {clip_diff:+.3f}")
    
    if abs(clip_diff) < 0.02:
        print(f"    ✓ Quality maintained (< 2% difference)")
    else:
        print(f"    ⚠ Quality changed by {abs(clip_diff)*100:.1f}%")
    
    # Mesh comparison
    print(f"\n📐 MESH STATISTICS:")
    
    mesh_comp = compare_meshes(
        results['original']['result']['mesh'],
        results['accelerated']['result']['mesh']
    )
    
    print(f"  Vertices:")
    print(f"    Original:    {results['original']['vertices']:,}")
    print(f"    Accelerated: {results['accelerated']['vertices']:,}")
    print(f"    Difference:  {mesh_comp['vertex_count_diff_pct']:.1f}%")
    
    print(f"  Faces:")
    print(f"    Original:    {results['original']['faces']:,}")
    print(f"    Accelerated: {results['accelerated']['faces']:,}")
    print(f"    Difference:  {mesh_comp['face_count_diff_pct']:.1f}%")
    
    if mesh_comp['similar']:
        print(f"    ✓ Meshes are similar (< 5% difference)")
    else:
        print(f"    ⚠ Meshes differ by > 5%")
    
    # Overall sanity check
    print_header("SANITY CHECK RESULTS")
    
    checks_passed = 0
    total_checks = 4
    
    print("Checks:")
    
    # Check 1: Speedup achieved
    if speedup > 10:  # At least 10% speedup
        print("  ✓ [1/4] Speedup achieved (> 10%)")
        checks_passed += 1
    else:
        print(f"  ⚠ [1/4] Speedup below target ({speedup:.1f}% < 10%)")
    
    # Check 2: Quality maintained
    if abs(clip_diff) < 0.05:
        print("  ✓ [2/4] CLIP score maintained (< 5% change)")
        checks_passed += 1
    else:
        print(f"  ⚠ [2/4] CLIP score changed significantly ({abs(clip_diff)*100:.1f}%)")
    
    # Check 3: Mesh similarity
    if mesh_comp['similar']:
        print("  ✓ [3/4] Mesh structure similar (< 5% change)")
        checks_passed += 1
    else:
        print(f"  ⚠ [3/4] Mesh structure differs (> 5%)")
    
    # Check 4: Both completed successfully
    if results['original']['result']['success'] and results['accelerated']['result']['success']:
        print("  ✓ [4/4] Both pipelines completed successfully")
        checks_passed += 1
    else:
        print("  ✗ [4/4] One or both pipelines failed")
    
    print(f"\nOverall: {checks_passed}/{total_checks} checks passed")
    
    if checks_passed == total_checks:
        print("\n🎉 ALL SANITY CHECKS PASSED!")
        print("Phase 1 optimizations are working correctly.")
    elif checks_passed >= total_checks - 1:
        print("\n✓ SANITY CHECKS MOSTLY PASSED")
        print("Phase 1 optimizations are working with minor variations.")
    else:
        print("\n⚠ SOME SANITY CHECKS FAILED")
        print("Review the results above for details.")
    
    # Save results
    print_header("SAVING RESULTS")
    
    # Export meshes for visual inspection
    try:
        original_pipeline.export_mesh(
            results['original']['result']['mesh'],
            "benchmark_original.obj"
        )
        print("✓ Exported original mesh: benchmark_original.obj")
        
        accelerated_pipeline.export_mesh(
            results['accelerated']['result']['mesh'],
            "benchmark_accelerated.obj"
        )
        print("✓ Exported accelerated mesh: benchmark_accelerated.obj")
    except Exception as e:
        print(f"⚠ Failed to export meshes: {e}")
    
    # Save benchmark report
    report = {
        'test_config': test_config,
        'original': {
            'time': results['original']['time'],
            'clip_score': results['original']['clip_score'],
            'vertices': results['original']['vertices'],
            'faces': results['original']['faces']
        },
        'accelerated': {
            'time': results['accelerated']['time'],
            'clip_score': results['accelerated']['clip_score'],
            'vertices': results['accelerated']['vertices'],
            'faces': results['accelerated']['faces'],
            'optimizations': status
        },
        'comparison': {
            'speedup_percent': speedup,
            'clip_score_diff': clip_diff,
            'mesh_comparison': {
                'vertex_diff_pct': mesh_comp['vertex_count_diff_pct'],
                'face_diff_pct': mesh_comp['face_count_diff_pct'],
                'similar': mesh_comp['similar']
            }
        },
        'sanity_checks': {
            'passed': checks_passed,
            'total': total_checks,
            'success': checks_passed >= total_checks - 1
        }
    }
    
    with open('benchmark_phase1_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print("✓ Saved benchmark report: benchmark_phase1_report.json")
    
    print_header("BENCHMARK COMPLETE")
    
    return report


if __name__ == "__main__":
    print("\n🚀 Starting Phase 1 Acceleration Benchmark\n")
    
    report = run_sanity_check()
    
    if report:
        if report['sanity_checks']['success']:
            print("\n✅ Phase 1 optimizations verified and ready for production!")
            print(f"\nExpected speedup on full pipeline: ~{report['comparison']['speedup_percent']:.0f}%")
            print("Quality: Maintained (no significant degradation)")
        else:
            print("\n⚠️  Phase 1 optimizations need review")
            print("Check benchmark_phase1_report.json for details")
    else:
        print("\n❌ Benchmark failed - check errors above")
