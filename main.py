"""
Text2FBX Pipeline - Main Entry Point
Optimized for Windows with RTX 3090
"""

import argparse
import sys
import os
import logging
import torch
from pathlib import Path
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))



def setup_logging(log_level: str = "INFO") -> None:
    """Setup logging configuration."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, log_level),
        format=log_format,
        handlers=[
            logging.FileHandler(
                f"logs/text2fbx_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
            ),
            logging.StreamHandler(),
        ],
    )


def check_system_requirements() -> bool:
    """Check if system meets requirements for the full pipeline (CUDA)."""
    print("Checking system requirements...")

    # Check CUDA availability
    if not torch.cuda.is_available():
        print("[ERROR] CUDA not available. RTX 3090 with CUDA required.")
        return False

    # Check GPU
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

    print(f"[OK] GPU detected: {gpu_name}")
    print(f"[OK] GPU memory: {gpu_memory_gb:.1f} GB")

    # Check for RTX 3090
    if "3090" not in gpu_name:
        print(f"[WARN] Not running on RTX 3090. Found: {gpu_name}")
        print("       Performance may vary from expected benchmarks.")

    # Check CUDA version
    cuda_version = torch.version.cuda
    print(f"[OK] CUDA version: {cuda_version}")

    if not (cuda_version and cuda_version.startswith("11.8")):
        print(f"[WARN] CUDA 11.8 recommended, found {cuda_version}")

    # Check available memory
    if gpu_memory_gb < 20:
        print(f"[WARN] Less than 24 GB VRAM detected ({gpu_memory_gb:.1f} GB)")
        print("       Some features may be limited.")

    return True


def main() -> int:
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Text2FBX - Generate 3D models from text prompts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "a wooden chair"
  python main.py "a sports car" --quality fast
  python main.py "a medieval castle" --quality quality --seed 42

Quality presets:
  fast     - Quick generation (~2s), lower quality
  balanced - Good balance of speed and quality (~4s)
  quality  - High quality output (~6s)
        """,
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        help="Text prompt describing the 3D object to generate",
    )

    parser.add_argument(
        "--quality",
        choices=["fast", "balanced", "quality"],
        default="balanced",
        help="Quality preset (default: balanced)",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible results",
    )

    parser.add_argument(
        "--config",
        default="configs/config_3090.yaml",
        help="Path to configuration file",
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable caching",
    )

    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark mode",
    )

    parser.add_argument(
        "--batch",
        type=str,
        help="Path to file with multiple prompts (one per line)",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        help="Custom output directory",
    )

    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    # Check system requirements
    if not check_system_requirements():
        logger.error("System requirements not met")
        return 1

    print("\n" + "=" * 60)
    print("Text2FBX Pipeline - RTX 3090 Optimized")
    print("=" * 60 + "\n")

    try:
        # Defer heavy imports until after checks/parse
        from src.core.pipeline import Text2FBXPipeline

        # Initialize pipeline
        logger.info("Initializing pipeline...")
        pipeline = Text2FBXPipeline(config_path=args.config)

        # Benchmark mode
        if args.benchmark:
            print("\n[INFO] Running benchmark...")
            test_prompts = [
                "a simple cube",
                "a wooden chair",
                "a sports car",
                "a medieval castle",
                "a human character",
            ]

            results = pipeline.benchmark(test_prompts)

            print("\n[INFO] Benchmark Results:")
            print(
                f"   Average time: {results['avg_time']:.2f}s +/- {results['std_time']:.2f}s"
            )
            print(f"   Min time: {results['min_time']:.2f}s")
            print(f"   Max time: {results['max_time']:.2f}s")
            print(f"   Avg memory: {results['avg_memory_gb']:.2f} GB")

            # Save benchmark results
            benchmark_file = (
                f"logs/benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            with open(benchmark_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"\n[INFO] Benchmark saved to {benchmark_file}")

            return 0

        # Batch mode
        if args.batch:
            print(f"\n[INFO] Processing batch from {args.batch}")
            with open(args.batch, "r", encoding="utf-8") as f:
                prompts = [line.strip() for line in f if line.strip()]

            success_count = 0
            for i, prompt in enumerate(prompts, 1):
                print(f"\n[{i}/{len(prompts)}] Processing: {prompt}")
                result = pipeline.generate(
                    prompt,
                    quality=args.quality,
                    seed=args.seed,
                    use_cache=not args.no_cache,
                )

                if result.get("success"):
                    success_count += 1
                    print(f"   [OK] Success: {result['fbx_path']}")
                else:
                    print(f"   [ERROR] Failed: {result.get('error')}")

            print(
                f"\n[INFO] Batch complete: {success_count}/{len(prompts)} successful"
            )
            return 0

        # Single prompt mode
        if not args.prompt:
            # Interactive mode
            print("[INFO] Interactive mode - enter prompts to generate 3D models")
            print("       Type 'quit' to exit\n")

            while True:
                prompt = input("Enter prompt: ").strip()

                if prompt.lower() in ["quit", "exit", "q"]:
                    break

                if not prompt:
                    continue

                print(f"\n[INFO] Generating: {prompt}")
                result = pipeline.generate(
                    prompt,
                    quality=args.quality,
                    seed=args.seed,
                    use_cache=not args.no_cache,
                )

                if result.get("success"):
                    print(
                        f"[OK] Success! Generated in {result['metrics']['total_time']:.2f}s"
                    )
                    print(f"  Output: {result['fbx_path']}")
                    print(
                        f"  Memory: {result['metrics']['peak_memory_gb']:.2f} GB"
                    )
                else:
                    print(f"[ERROR] Failed: {result.get('error')}")

                print()
        else:
            # Single prompt execution
            print(f"[INFO] Generating: {args.prompt}")
            print(f"   Quality: {args.quality}")
            if args.seed is not None:
                print(f"   Seed: {args.seed}")

            result = pipeline.generate(
                args.prompt,
                quality=args.quality,
                seed=args.seed,
                use_cache=not args.no_cache,
            )

            if result.get("success"):
                print("\n[OK] Generation successful!")
                print(f"   Time: {result['metrics']['total_time']:.2f}s")
                print(f"   Memory: {result['metrics']['peak_memory_gb']:.2f} GB")
                print(f"   Output: {result['fbx_path']}")

                # Print detailed metrics
                if args.log_level == "DEBUG":
                    print("\n[INFO] Detailed metrics:")
                    for key, value in result["metrics"].items():
                        if key not in ("total_time", "peak_memory_gb"):
                            print(f"   {key}: {value:.3f}s")
            else:
                print(f"\n[ERROR] Generation failed: {result.get('error')}")
                return 1

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        return 130

    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1

    finally:
        # Cleanup
        if "pipeline" in locals():
            try:
                pipeline.clear_cache()
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
