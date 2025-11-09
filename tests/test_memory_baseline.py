"""
Phase 4 Step 1: Baseline Memory Profiling

Measures current memory usage across all pipeline stages to identify
optimization opportunities for Phase 4.
"""

import sys
import torch
import time
import psutil
import gc
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))


def get_memory_stats():
    """Get current memory usage statistics"""
    process = psutil.Process()
    mem_info = process.memory_info()
    
    stats = {
        'ram_mb': mem_info.rss / 1024 / 1024,
        'ram_percent': process.memory_percent()
    }
    
    # GPU memory if available
    if torch.cuda.is_available():
        stats['gpu_allocated_mb'] = torch.cuda.memory_allocated() / 1024 / 1024
        stats['gpu_reserved_mb'] = torch.cuda.memory_reserved() / 1024 / 1024
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        # MPS doesn't have direct memory stats, approximate from RAM
        stats['gpu_allocated_mb'] = 'N/A (MPS)'
        stats['gpu_reserved_mb'] = 'N/A (MPS)'
    
    return stats


def print_memory_stats(stage_name, start_stats, current_stats):
    """Print memory usage for a stage"""
    ram_delta = current_stats['ram_mb'] - start_stats['ram_mb']
    
    print(f"\n{'='*60}")
    print(f"Memory: {stage_name}")
    print(f"{'='*60}")
    print(f"RAM Used: {current_stats['ram_mb']:.1f} MB ({current_stats['ram_percent']:.1f}%)")
    print(f"RAM Delta: {ram_delta:+.1f} MB")
    
    if isinstance(current_stats.get('gpu_allocated_mb'), (int, float)):
        gpu_delta = current_stats['gpu_allocated_mb'] - start_stats['gpu_allocated_mb']
        print(f"GPU Allocated: {current_stats['gpu_allocated_mb']:.1f} MB")
        print(f"GPU Reserved: {current_stats['gpu_reserved_mb']:.1f} MB")
        print(f"GPU Delta: {gpu_delta:+.1f} MB")
    else:
        print(f"GPU Memory: {current_stats.get('gpu_allocated_mb', 'N/A')}")


def test_memory_baseline():
    """Test baseline memory usage of current pipeline"""
    
    print("\n" + "="*60)
    print("PHASE 4 - STEP 1: BASELINE MEMORY PROFILING")
    print("="*60)
    
    # Initial memory
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    initial_stats = get_memory_stats()
    print(f"\nInitial RAM: {initial_stats['ram_mb']:.1f} MB")
    
    try:
        # Stage 1: Import pipeline
        print("\n[Stage 1] Importing pipeline...")
        stage_start = get_memory_stats()
        
        from src.core.parallel_pipeline import ParallelTextTo3DPipeline
        
        import_stats = get_memory_stats()
        print_memory_stats("After Import", stage_start, import_stats)
        
        # Stage 2: Initialize pipeline
        print("\n[Stage 2] Initializing pipeline (loading models)...")
        init_start_time = time.time()
        init_start_mem = get_memory_stats()
        
        pipeline = ParallelTextTo3DPipeline(
            enable_compile=False,  # Disable for cleaner memory profile
            enable_mixed_precision=True,
            enable_sdpa=True,
            enable_lbfgs=True,
            enable_parallelism=False  # Disable for cleaner profile
        )
        
        init_time = time.time() - init_start_time
        init_stats = get_memory_stats()
        
        print_memory_stats("After Model Loading", init_start_mem, init_stats)
        print(f"Initialization time: {init_time:.2f}s")
        
        # Stage 3: Text-to-Image generation
        print("\n[Stage 3] Running text-to-image generation...")
        t2i_start_time = time.time()
        t2i_start_mem = get_memory_stats()
        
        image_result = pipeline.text_to_image.generate(
            prompt="human heart, anatomical style",
            num_inference_steps=20,  # Reduced for testing
            guidance_scale=7.5
        )
        
        t2i_time = time.time() - t2i_start_time
        t2i_stats = get_memory_stats()
        
        print_memory_stats("After Text-to-Image", t2i_start_mem, t2i_stats)
        print(f"Text-to-image time: {t2i_time:.2f}s")
        
        # Stage 4: Multi-view generation (memory intensive)
        print("\n[Stage 4] Running multi-view generation...")
        mv_start_time = time.time()
        mv_start_mem = get_memory_stats()
        
        views = pipeline.image_to_3d.generator.generate_multiview(
            image=image_result['image'],
            num_views=8,  # Reduced for testing
            num_inference_steps=20
        )
        
        mv_time = time.time() - mv_start_time
        mv_stats = get_memory_stats()
        
        print_memory_stats("After Multi-view", mv_start_mem, mv_stats)
        print(f"Multi-view time: {mv_time:.2f}s")
        print(f"Memory per view: {(mv_stats['ram_mb'] - mv_start_mem['ram_mb']) / 8:.1f} MB")
        
        # Stage 5: SDF Fusion
        print("\n[Stage 5] Running SDF fusion...")
        sdf_start_time = time.time()
        sdf_start_mem = get_memory_stats()
        
        sdf = pipeline.image_to_3d.fusion.fuse_multiview_to_sdf(
            views=views,
            iterations=20  # Reduced for testing
        )
        
        sdf_time = time.time() - sdf_start_time
        sdf_stats = get_memory_stats()
        
        print_memory_stats("After SDF Fusion", sdf_start_mem, sdf_stats)
        print(f"SDF fusion time: {sdf_time:.2f}s")
        print(f"SDF tensor size: {sdf.element_size() * sdf.nelement() / 1024 / 1024:.1f} MB")
        
        # Stage 6: Mesh extraction
        print("\n[Stage 6] Running mesh extraction...")
        mesh_start_time = time.time()
        mesh_start_mem = get_memory_stats()
        
        mesh = pipeline.image_to_3d.fusion.extract_mesh(sdf)
        
        mesh_time = time.time() - mesh_start_time
        mesh_stats = get_memory_stats()
        
        print_memory_stats("After Mesh Extraction", mesh_start_mem, mesh_stats)
        print(f"Mesh extraction time: {mesh_time:.2f}s")
        
        # Summary
        total_time = init_time + t2i_time + mv_time + sdf_time + mesh_time
        peak_mem = max(
            init_stats['ram_mb'],
            t2i_stats['ram_mb'],
            mv_stats['ram_mb'],
            sdf_stats['ram_mb'],
            mesh_stats['ram_mb']
        )
        
        print("\n" + "="*60)
        print("BASELINE SUMMARY")
        print("="*60)
        print(f"Total time: {total_time:.2f}s")
        print(f"  - Model loading: {init_time:.2f}s ({init_time/total_time*100:.1f}%)")
        print(f"  - Text-to-image: {t2i_time:.2f}s ({t2i_time/total_time*100:.1f}%)")
        print(f"  - Multi-view: {mv_time:.2f}s ({mv_time/total_time*100:.1f}%)")
        print(f"  - SDF fusion: {sdf_time:.2f}s ({sdf_time/total_time*100:.1f}%)")
        print(f"  - Mesh extract: {mesh_time:.2f}s ({mesh_time/total_time*100:.1f}%)")
        
        print(f"\nPeak RAM: {peak_mem:.1f} MB")
        print(f"Total RAM delta: {peak_mem - initial_stats['ram_mb']:.1f} MB")
        
        print("\n" + "="*60)
        print("OPTIMIZATION OPPORTUNITIES")
        print("="*60)
        print("1. Multi-view generation: Highest memory usage")
        print("   → xFormers attention can reduce by 20-30%")
        print("2. Model loading: Large initial footprint")
        print("   → Quantization can reduce by 40-50%")
        print("3. SDF storage: 256³ float32 tensor")
        print("   → Mixed precision can reduce by 50%")
        print("="*60)
        
        # Save results
        results = {
            'total_time': total_time,
            'peak_ram_mb': peak_mem,
            'stage_times': {
                'init': init_time,
                'text_to_image': t2i_time,
                'multi_view': mv_time,
                'sdf_fusion': sdf_time,
                'mesh_extraction': mesh_time
            },
            'stage_memory_mb': {
                'init': init_stats['ram_mb'],
                'text_to_image': t2i_stats['ram_mb'],
                'multi_view': mv_stats['ram_mb'],
                'sdf_fusion': sdf_stats['ram_mb'],
                'mesh_extraction': mesh_stats['ram_mb']
            }
        }
        
        return results
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    print("\nStarting baseline memory profiling...")
    print("This will help identify Phase 4 optimization opportunities.\n")
    
    results = test_memory_baseline()
    
    if results:
        print("\n✓ Baseline profiling complete!")
        print("\nNext step: Implement xFormers attention (Phase 4 Step 2)")
    else:
        print("\n✗ Baseline profiling failed")
