#!/usr/bin/env python3
"""
Master Script to Execute Tasks 1-4, 7, and 10
Runs all implementation tasks in sequence with error handling
"""

import sys
import subprocess
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_task(task_num: int, description: str, command: list, critical: bool = True) -> bool:
    """
    Run a single task
    
    Args:
        task_num: Task number
        description: Task description
        command: Command to execute
        critical: If True, stop on failure
        
    Returns:
        Success status
    """
    
    print("\n" + "="*70)
    print(f"TASK {task_num}: {description}")
    print("="*70)
    print(f"Command: {' '.join(command)}\n")
    
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=False,
            text=True
        )
        
        print(f"\n✓ Task {task_num} completed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Task {task_num} failed with exit code {e.returncode}")
        
        if critical:
            print("\nThis is a critical task. Stopping execution.")
            return False
        else:
            print("\nContinuing with next task...")
            return True
    
    except Exception as e:
        print(f"\n✗ Task {task_num} failed with error: {e}")
        
        if critical:
            return False
        else:
            return True


def main():
    """Main execution function"""
    
    print("\n" + "="*70)
    print("MEDICAL 3D PIPELINE - TASK EXECUTION")
    print("="*70)
    print("\nThis script will execute:")
    print("  Task 1: Verify environment and dependencies")
    print("  Task 2: Download Zero123 model (~5GB)")
    print("  Task 3: Run quick pipeline test")
    print("  Task 4: Run full benchmarks")
    print("  Task 7: Test medical validation")
    print("  Task 10: Test dataset integration")
    print("\n" + "="*70)
    
    # Check Python version
    if sys.version_info < (3, 8):
        logger.error("Python 3.8+ required")
        sys.exit(1)
    
    # Change to project root
    project_root = Path(__file__).parent.parent
    import os
    os.chdir(project_root)
    
    # Task 1: Verify environment
    success = run_task(
        1,
        "Verify Environment",
        ["python3", "check_environment_macos.py"],
        critical=True
    )
    if not success:
        sys.exit(1)
    
    # Task 2: Download Zero123 model
    success = run_task(
        2,
        "Download Zero123 Model",
        ["python3", "scripts/download_zero123.py"],
        critical=True
    )
    if not success:
        sys.exit(1)
    
    # Task 3: Quick pipeline test
    print("\n" + "="*70)
    print("TASK 3: Quick Pipeline Test")
    print("="*70)
    print("This may take 2-5 minutes on Apple Silicon (MPS)")
    print("Running optimized_medical_pipeline.py with small test...\n")
    
    success = run_task(
        3,
        "Quick Pipeline Test",
        ["python3", "src/core/optimized_medical_pipeline.py"],
        critical=False  # Non-critical - model might not be available
    )
    
    # Task 4: Full benchmarks
    if success:
        print("\n" + "="*70)
        print("TASK 4: Full Benchmarks")
        print("="*70)
        print("This will take 15-30 minutes depending on hardware")
        print("Benchmarking all optimizations...\n")
        
        # Ask user if they want to run full benchmarks
        response = input("Run full benchmarks? This will take 15-30 min (y/n): ").strip().lower()
        
        if response in ['y', 'yes']:
            success = run_task(
                4,
                "Full Benchmarks",
                ["python3", "tests/benchmark_optimizations.py"],
                critical=False
            )
        else:
            print("Skipping full benchmarks.")
    
    # Task 7: Medical validation test
    print("\n" + "="*70)
    print("TASK 7: Medical Validation Test")
    print("="*70)
    print("Testing medical accuracy validation module...\n")
    
    run_task(
        7,
        "Medical Validation",
        ["python3", "src/validation/medical_validator.py"],
        critical=False
    )
    
    # Task 10: Dataset integration test
    print("\n" + "="*70)
    print("TASK 10: Dataset Integration Test")
    print("="*70)
    print("Testing medical dataset loader...\n")
    
    run_task(
        10,
        "Dataset Integration",
        ["python3", "src/data/medical_dataset_loader.py"],
        critical=False
    )
    
    # Final summary
    print("\n" + "="*70)
    print("EXECUTION COMPLETE")
    print("="*70)
    print("\n✓ All tasks executed")
    print("\nNext steps:")
    print("  1. Review benchmark results in benchmark_results.json")
    print("  2. Check generated outputs in outputs/ directory")
    print("  3. Add medical datasets to data/medical/")
    print("  4. Run full medical-grade tests with real data")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
