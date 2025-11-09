"""
Optimized Text-to-3D Pipeline for RTX 3090 (24GB VRAM)
Implements Direct2.5 + ATT3D + GPU-accelerated Marching Cubes
"""

import torch
import torch.nn.functional as F
import numpy as np
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import psutil
import gc

from ..models.direct25 import Direct25Model
from ..models.att3d import ATT3DAccelerator
from ..models.text_encoder import CLIPTextEncoder
from ..utils.gpu_marching_cubes import GPUMarchingCubes
from ..utils.mesh_optimizer import MeshOptimizer
from ..utils.memory_manager import MemoryManager
from ..export.fbx_exporter import FBXExporter

logger = logging.getLogger(__name__)

@dataclass
class PipelineMetrics:
    """Metrics collection for pipeline performance"""
    prompt_encoding_time: float = 0.0
    triplane_generation_time: float = 0.0
    sdf_fusion_time: float = 0.0
    marching_cubes_time: float = 0.0
    post_processing_time: float = 0.0
    export_time: float = 0.0
    total_time: float = 0.0
    peak_memory_gb: float = 0.0
    
class Text2FBXPipeline:
    """Main pipeline for text-to-3D generation optimized for RTX 3090"""
    
    def __init__(self, config_path: str = "configs/config_3090.yaml"):
        """
        Initialize pipeline with RTX 3090 optimizations
        
        Args:
            config_path: Path to configuration file
        """
        self.config = self._load_config(config_path)
        self.device = self._setup_device()
        self.memory_manager = MemoryManager(device=self.device)
        
        # Initialize models
        self._init_models()
        
        # Setup CUDA optimizations
        self._setup_cuda_optimizations()
        
        # Initialize cache
        self.cache = {}
        self.metrics = PipelineMetrics()
        
        logger.info("Pipeline initialized for RTX 3090")
        
    def _load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML"""
        import yaml
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _setup_device(self) -> torch.device:
        """Setup CUDA device with RTX 3090 optimizations"""
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available. RTX 3090 required.")
        
        device = torch.device(f"cuda:{self.config['device']['cuda_device']}")
        
        # Set memory fraction
        torch.cuda.set_per_process_memory_fraction(
            self.config['device']['memory_fraction']
        )
        
        # Enable TF32 for Ampere architecture (3090)
        torch.backends.cuda.matmul.allow_tf32 = self.config['device']['enable_tf32']
        torch.backends.cudnn.allow_tf32 = self.config['device']['enable_tf32']
        
        # Enable cudNN auto-tuner
        torch.backends.cudnn.benchmark = self.config['device']['cudnn_benchmark']
        
        logger.info(f"Using device: {device}")
        logger.info(f"GPU: {torch.cuda.get_device_name(device)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(device).total_memory / 1e9:.1f} GB")
        
        return device
    
    def _init_models(self):
        """Initialize all models with memory-efficient settings"""
        logger.info("Loading models...")
        
        # Text encoder (CLIP)
        self.text_encoder = CLIPTextEncoder(
            model_name=self.config['model']['text_encoder']['model_name'],
            device=self.device,
            use_fp16=self.config['model']['text_encoder']['use_fp16']
        )
        
        # Direct2.5 model
        self.direct25 = Direct25Model(
            checkpoint=self.config['model']['direct25']['checkpoint'],
            device=self.device,
            use_xformers=self.config['model']['direct25']['use_xformers'],
            mixed_precision=self.config['device']['mixed_precision']
        )
        
        # ATT3D accelerator (optional)
        if self.config['model']['att3d']['enabled']:
            self.att3d = ATT3DAccelerator(
                checkpoint=self.config['model']['att3d']['checkpoint'],
                categories=self.config['model']['att3d']['categories'],
                device=self.device,
                cache_size=self.config['model']['att3d']['cache_size']
            )
        else:
            self.att3d = None
            
        # GPU-accelerated marching cubes
        self.marching_cubes = GPUMarchingCubes(
            device=self.device,
            chunk_size=self.config['generation']['marching_cubes']['chunk_size'],
            parallel_streams=self.config['generation']['marching_cubes']['parallel_streams']
        )
        
        # Mesh optimizer
        self.mesh_optimizer = MeshOptimizer(
            device=self.device,
            config=self.config['generation']['post_processing']
        )
        
        # FBX exporter
        self.fbx_exporter = FBXExporter(
            config=self.config['export']['fbx']
        )
        
        logger.info("Models loaded successfully")
        
    def _setup_cuda_optimizations(self):
        """Setup CUDA-specific optimizations for RTX 3090"""
        if self.config['optimization']['use_cuda_graphs']:
            # Prepare for CUDA graphs (requires static shapes)
            self.use_cuda_graphs = True
            self.cuda_graph = None
            logger.info("CUDA graphs enabled")
        else:
            self.use_cuda_graphs = False
            
        # Compile models with torch.compile (PyTorch 2.0+)
        if hasattr(torch, 'compile'):
            compile_mode = self.config['optimization']['compile_mode']
            self.direct25.model = torch.compile(
                self.direct25.model,
                mode=compile_mode
            )
            logger.info(f"Models compiled with mode: {compile_mode}")
    
    @torch.cuda.amp.autocast(enabled=True)
    def generate(
        self,
        prompt: str,
        quality: str = "balanced",
        seed: Optional[int] = None,
        use_cache: bool = True
    ) -> Dict[str, Any]:
        """
        Generate 3D model from text prompt
        
        Args:
            prompt: Text description of the 3D object
            quality: Quality preset ("fast", "balanced", "quality")
            seed: Random seed for reproducibility
            use_cache: Whether to use cached results
            
        Returns:
            Dictionary containing the generated mesh and metadata
        """
        start_time = time.time()
        
        # Check cache
        cache_key = f"{prompt}_{quality}_{seed}"
        if use_cache and cache_key in self.cache:
            logger.info("Using cached result")
            return self.cache[cache_key]
        
        # Set random seed
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            
        # Apply quality preset
        preset = self.config['generation']['presets'][quality]
        
        try:
            # Step 1: Encode text prompt
            logger.info(f"Encoding prompt: {prompt}")
            t0 = time.time()
            
            text_embedding = self.text_encoder.encode(prompt)
            
            self.metrics.prompt_encoding_time = time.time() - t0
            
            # Step 2: Check ATT3D for fast generation
            t0 = time.time()
            
            triplane = None
            
            # First try ATT3D bootstrap if available
            if self.att3d:
                bootstrap_triplane = self.att3d.bootstrap_generate(text_embedding, prompt)
                if bootstrap_triplane is not None:
                    logger.info("Using ATT3D bootstrap prototype")
                    triplane = bootstrap_triplane
                elif self.att3d.can_handle(prompt):
                    logger.info("Using ATT3D accelerated generation (fallback)")
                    triplane = self.att3d.generate_fast(text_embedding)
                    
            # Fall back to Direct2.5 if ATT3D didn't work
            if triplane is None:
                logger.info("Using Direct2.5 generation")
                triplane = self._generate_with_direct25(
                    text_embedding,
                    resolution=preset['sdf_resolution']
                )
            
            self.metrics.triplane_generation_time = time.time() - t0
            
            # Step 3: Fuse to SDF
            logger.info("Fusing triplane to SDF...")
            t0 = time.time()
            
            sdf_grid = self._fuse_to_sdf(
                triplane,
                resolution=preset['sdf_resolution']
            )
            
            self.metrics.sdf_fusion_time = time.time() - t0
            
            # Step 4: Extract mesh with GPU marching cubes
            logger.info("Extracting mesh...")
            t0 = time.time()
            
            vertices, faces = self.marching_cubes.extract_mesh(
                sdf_grid,
                level=0.0,
                adaptive=self.config['generation']['marching_cubes']['adaptive_sampling']
            )
            
            self.metrics.marching_cubes_time = time.time() - t0
            
            # Step 5: Post-process mesh
            logger.info("Post-processing mesh...")
            t0 = time.time()
            
            mesh = self.mesh_optimizer.optimize(
                vertices,
                faces,
                target_faces=preset['mesh_vertices'],
                texture_resolution=preset['texture_resolution']
            )
            
            self.metrics.post_processing_time = time.time() - t0
            
            # Step 6: Export to FBX
            logger.info("Exporting to FBX...")
            t0 = time.time()
            
            output_path = self._get_output_path(prompt, quality)
            fbx_path = self.fbx_exporter.export(
                mesh,
                output_path,
                embed_textures=self.config['export']['fbx']['embed_textures']
            )
            
            self.metrics.export_time = time.time() - t0
            
            # Calculate total time and memory
            self.metrics.total_time = time.time() - start_time
            self.metrics.peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9
            
            # Prepare result
            result = {
                'success': True,
                'fbx_path': fbx_path,
                'mesh': mesh,
                'metrics': self.metrics.__dict__,
                'config': {
                    'prompt': prompt,
                    'quality': quality,
                    'seed': seed
                }
            }
            
            # Cache result
            if use_cache:
                self.cache[cache_key] = result
                
            logger.info(f"Generation completed in {self.metrics.total_time:.2f}s")
            logger.info(f"Peak memory: {self.metrics.peak_memory_gb:.2f} GB")
            
            return result
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'metrics': self.metrics.__dict__
            }
        finally:
            # Clear memory
            self.memory_manager.clear_cache()
            
    def _generate_with_direct25(
        self,
        text_embedding: torch.Tensor,
        resolution: int
    ) -> torch.Tensor:
        """Generate triplane with Direct2.5"""
        
        # Configure for 3-view generation (faster than 4+)
        num_views = self.config['model']['direct25']['num_views']
        
        with torch.cuda.amp.autocast():
            # Generate multi-view normals and images
            outputs = self.direct25.generate(
                text_embedding,
                num_views=num_views,
                resolution=resolution,
                num_inference_steps=50  # Reduced for speed
            )
            
        # Extract triplane representation
        triplane = self._extract_triplane(outputs)
        
        return triplane
    
    def _extract_triplane(self, outputs: Dict) -> torch.Tensor:
        """Extract triplane from multi-view outputs"""
        # Combine XY, XZ, YZ planes
        normals = outputs['normals']  # [3, H, W, 3]
        
        # Stack into triplane format
        triplane = torch.stack([
            normals[0],  # XY plane
            normals[1],  # XZ plane
            normals[2],  # YZ plane
        ], dim=0)
        
        return triplane
    
    def _fuse_to_sdf(
        self,
        triplane: torch.Tensor,
        resolution: int
    ) -> torch.Tensor:
        """Fuse triplane to SDF grid using differentiable rendering"""
        
        # Initialize SDF grid
        sdf_grid = torch.zeros(
            (resolution, resolution, resolution),
            device=self.device,
            dtype=torch.float16 if self.config['device']['mixed_precision'] else torch.float32
        )
        
        # Optimization parameters
        sdf_grid.requires_grad_(True)
        optimizer = torch.optim.Adam([sdf_grid], lr=self.config['generation']['fusion']['learning_rate'])
        
        # Fusion iterations
        for i in range(self.config['generation']['fusion']['iterations']):
            optimizer.zero_grad()
            
            # Render SDF from current grid
            rendered_normals = self._render_sdf_normals(sdf_grid)
            
            # Compute loss against triplane
            loss = F.mse_loss(rendered_normals, triplane)
            
            # Add eikonal regularization
            if self.config['generation']['fusion']['use_eikonal']:
                eikonal_loss = self._compute_eikonal_loss(sdf_grid)
                loss += 0.1 * eikonal_loss
                
            loss.backward()
            optimizer.step()
            
            if i % 20 == 0:
                logger.debug(f"Fusion iteration {i}: loss = {loss.item():.4f}")
                
        return sdf_grid.detach()
    
    def _render_sdf_normals(self, sdf_grid: torch.Tensor) -> torch.Tensor:
        """Render normals from SDF grid"""
        # Compute gradients as normals
        gradients = torch.gradient(sdf_grid)
        normals = torch.stack(gradients, dim=-1)
        normals = F.normalize(normals, dim=-1)
        
        # Project to three orthogonal views
        h, w, d = sdf_grid.shape
        
        # XY plane (z=d//2)
        xy_normals = normals[:, :, d//2]
        
        # XZ plane (y=w//2)
        xz_normals = normals[:, w//2, :]
        
        # YZ plane (x=h//2)
        yz_normals = normals[h//2, :, :]
        
        return torch.stack([xy_normals, xz_normals, yz_normals], dim=0)
    
    def _compute_eikonal_loss(self, sdf_grid: torch.Tensor) -> torch.Tensor:
        """Compute eikonal loss for SDF regularization"""
        gradients = torch.gradient(sdf_grid)
        gradient_norm = torch.sqrt(sum(g**2 for g in gradients) + 1e-6)
        eikonal_loss = F.mse_loss(gradient_norm, torch.ones_like(gradient_norm))
        return eikonal_loss
    
    def _get_output_path(self, prompt: str, quality: str) -> Path:
        """Generate output path for the mesh"""
        import hashlib
        from datetime import datetime
        
        # Create output directory
        output_dir = Path(self.config['export']['output_dir'])
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate unique filename
        prompt_hash = hashlib.md5(prompt.encode()).hexdigest()[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{quality}_{prompt_hash}_{timestamp}"
        
        return output_dir / filename
    
    def benchmark(self, prompts: list, quality: str = "balanced") -> Dict:
        """Benchmark pipeline performance"""
        results = []
        
        for prompt in prompts:
            logger.info(f"Benchmarking: {prompt}")
            result = self.generate(prompt, quality=quality, use_cache=False)
            results.append(result['metrics'])
            
        # Compute statistics
        times = [r['total_time'] for r in results]
        memories = [r['peak_memory_gb'] for r in results]
        
        stats = {
            'num_prompts': len(prompts),
            'avg_time': np.mean(times),
            'std_time': np.std(times),
            'min_time': np.min(times),
            'max_time': np.max(times),
            'avg_memory_gb': np.mean(memories),
            'max_memory_gb': np.max(memories),
            'results': results
        }
        
        return stats
    
    def clear_cache(self):
        """Clear all caches"""
        self.cache.clear()
        self.memory_manager.clear_cache()
        torch.cuda.empty_cache()
        gc.collect()
        logger.info("Caches cleared")


if __name__ == "__main__":
    # Test pipeline
    pipeline = Text2FBXPipeline()
    
    # Test generation
    result = pipeline.generate(
        prompt="a detailed wooden chair with ornate carvings",
        quality="balanced"
    )
    
    if result['success']:
        print(f"Success! FBX saved to: {result['fbx_path']}")
        print(f"Generation time: {result['metrics']['total_time']:.2f}s")
        print(f"Peak memory: {result['metrics']['peak_memory_gb']:.2f} GB")
    else:
        print(f"Generation failed: {result['error']}")