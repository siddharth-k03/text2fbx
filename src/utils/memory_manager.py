"""
Memory Management Utilities for RTX 3090 Optimization
Handles GPU memory allocation, caching, and cleanup
"""

import torch
import gc
import logging
import psutil
import GPUtil
from typing import Dict, Any, Optional
from functools import wraps

logger = logging.getLogger(__name__)


class MemoryManager:
    """GPU memory management for RTX 3090 optimization"""
    
    def __init__(
        self,
        device: torch.device = None,
        memory_fraction: float = 0.95,
        enable_monitoring: bool = True
    ):
        """
        Initialize memory manager
        
        Args:
            device: Torch device
            memory_fraction: Fraction of GPU memory to use
            enable_monitoring: Whether to enable memory monitoring
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.memory_fraction = memory_fraction
        self.enable_monitoring = enable_monitoring
        
        # Memory statistics
        self.peak_memory = 0
        self.current_memory = 0
        
        # Setup GPU memory fraction
        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(memory_fraction)
            
        logger.info(f"Memory manager initialized with {memory_fraction*100}% GPU memory allocation")
        
    def get_memory_info(self) -> Dict[str, Any]:
        """
        Get current memory information
        
        Returns:
            Dictionary with memory statistics
        """
        info = {
            "device": str(self.device),
            "cuda_available": torch.cuda.is_available()
        }
        
        if torch.cuda.is_available():
            # GPU memory
            info["gpu"] = {
                "allocated": torch.cuda.memory_allocated(self.device) / 1e9,
                "reserved": torch.cuda.memory_reserved(self.device) / 1e9,
                "max_allocated": torch.cuda.max_memory_allocated(self.device) / 1e9,
                "max_reserved": torch.cuda.max_memory_reserved(self.device) / 1e9,
            }
            
            # Get total GPU memory
            try:
                gpus = GPUtil.getGPUs()
                if gpus:
                    gpu = gpus[0]  # Assuming first GPU
                    info["gpu"]["total"] = gpu.memoryTotal / 1024  # Convert to GB
                    info["gpu"]["free"] = gpu.memoryFree / 1024
                    info["gpu"]["used"] = gpu.memoryUsed / 1024
                    info["gpu"]["utilization"] = gpu.memoryUtil
            except:
                pass
                
        # System RAM
        ram = psutil.virtual_memory()
        info["ram"] = {
            "total": ram.total / 1e9,
            "available": ram.available / 1e9,
            "used": ram.used / 1e9,
            "percent": ram.percent
        }
        
        return info
        
    def clear_cache(self):
        """Clear GPU cache and run garbage collection"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
        gc.collect()
        
        logger.debug("Cache cleared")
        
    def optimize_memory(self):
        """Optimize memory by clearing unnecessary allocations"""
        self.clear_cache()
        
        # Reset peak memory stats
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            
        logger.info("Memory optimized")
        
    def check_memory_available(self, required_gb: float) -> bool:
        """
        Check if required memory is available
        
        Args:
            required_gb: Required memory in GB
            
        Returns:
            Whether sufficient memory is available
        """
        info = self.get_memory_info()
        
        if torch.cuda.is_available():
            available = info["gpu"].get("free", 0)
            return available >= required_gb
        else:
            available = info["ram"]["available"]
            return available >= required_gb
            
    def monitor_memory(self, func):
        """
        Decorator to monitor memory usage of a function
        
        Args:
            func: Function to monitor
            
        Returns:
            Wrapped function
        """
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not self.enable_monitoring:
                return func(*args, **kwargs)
                
            # Get initial memory
            start_memory = self.get_memory_info()
            
            # Run function
            result = func(*args, **kwargs)
            
            # Get final memory
            end_memory = self.get_memory_info()
            
            # Log memory usage
            if torch.cuda.is_available():
                memory_used = end_memory["gpu"]["allocated"] - start_memory["gpu"]["allocated"]
                logger.info(f"{func.__name__} used {memory_used:.2f} GB GPU memory")
            
            return result
            
        return wrapper
        
    def allocate_tensor(
        self,
        shape: tuple,
        dtype: torch.dtype = torch.float32,
        requires_grad: bool = False
    ) -> torch.Tensor:
        """
        Safely allocate a tensor with memory checking
        
        Args:
            shape: Tensor shape
            dtype: Data type
            requires_grad: Whether tensor requires gradients
            
        Returns:
            Allocated tensor
        """
        # Calculate required memory
        element_size = torch.tensor([], dtype=dtype).element_size()
        num_elements = 1
        for dim in shape:
            num_elements *= dim
        required_gb = (num_elements * element_size) / 1e9
        
        # Check if memory is available
        if not self.check_memory_available(required_gb * 1.2):  # 20% buffer
            logger.warning(f"Insufficient memory for tensor of size {shape}")
            self.clear_cache()
            
            # Check again after clearing
            if not self.check_memory_available(required_gb):
                raise RuntimeError(f"Cannot allocate {required_gb:.2f} GB for tensor")
                
        # Allocate tensor
        tensor = torch.zeros(shape, dtype=dtype, device=self.device, requires_grad=requires_grad)
        
        return tensor
        
    def profile_memory_usage(self) -> str:
        """
        Get detailed memory profiling information
        
        Returns:
            Formatted string with memory profile
        """
        info = self.get_memory_info()
        
        profile = []
        profile.append("=" * 50)
        profile.append("MEMORY PROFILE")
        profile.append("=" * 50)
        
        if torch.cuda.is_available() and "gpu" in info:
            profile.append("\nGPU Memory:")
            profile.append(f"  Total:     {info['gpu'].get('total', 'N/A'):.2f} GB")
            profile.append(f"  Allocated: {info['gpu']['allocated']:.2f} GB")
            profile.append(f"  Reserved:  {info['gpu']['reserved']:.2f} GB")
            profile.append(f"  Free:      {info['gpu'].get('free', 'N/A'):.2f} GB")
            
        profile.append("\nRAM:")
        profile.append(f"  Total:     {info['ram']['total']:.2f} GB")
        profile.append(f"  Used:      {info['ram']['used']:.2f} GB")
        profile.append(f"  Available: {info['ram']['available']:.2f} GB")
        profile.append(f"  Percent:   {info['ram']['percent']:.1f}%")
        
        profile.append("=" * 50)
        
        return "\n".join(profile)
        
    def set_memory_efficient_mode(self, enabled: bool = True):
        """
        Enable or disable memory efficient mode
        
        Args:
            enabled: Whether to enable memory efficient mode
        """
        if enabled:
            # Enable gradient checkpointing globally if possible
            torch.cuda.empty_cache()
            
            # Set to use less memory
            if hasattr(torch, 'cuda') and hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                torch.cuda.set_per_process_memory_fraction(0.8)  # Use only 80%
                
            logger.info("Memory efficient mode enabled")
        else:
            # Reset to normal mode
            if hasattr(torch, 'cuda') and hasattr(torch.cuda, 'set_per_process_memory_fraction'):
                torch.cuda.set_per_process_memory_fraction(self.memory_fraction)
                
            logger.info("Memory efficient mode disabled")
            
    def estimate_model_memory(self, model: torch.nn.Module) -> float:
        """
        Estimate memory required for a model
        
        Args:
            model: PyTorch model
            
        Returns:
            Estimated memory in GB
        """
        total_params = 0
        total_buffers = 0
        
        # Count parameters
        for param in model.parameters():
            total_params += param.numel() * param.element_size()
            
        # Count buffers
        for buffer in model.buffers():
            total_buffers += buffer.numel() * buffer.element_size()
            
        # Convert to GB
        total_gb = (total_params + total_buffers) / 1e9
        
        # Account for gradients (roughly doubles memory)
        if any(p.requires_grad for p in model.parameters()):
            total_gb *= 2
            
        # Add overhead (activations, optimizer states, etc.)
        total_gb *= 1.5
        
        return total_gb