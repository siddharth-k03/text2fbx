"""
GPU-accelerated Marching Cubes implementation for RTX 3090
Uses CUDA kernels and parallel processing for fast mesh extraction
"""

import torch
import numpy as np
import cupy as cp
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# Marching cubes lookup tables
EDGE_TABLE = torch.tensor([
    0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
    0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
    # ... (full table would be 256 entries)
], dtype=torch.int32)

class GPUMarchingCubes:
    """GPU-accelerated Marching Cubes for RTX 3090"""
    
    def __init__(
        self,
        device: torch.device,
        chunk_size: int = 32,
        parallel_streams: int = 4
    ):
        """
        Initialize GPU Marching Cubes
        
        Args:
            device: CUDA device
            chunk_size: Size of chunks for parallel processing
            parallel_streams: Number of CUDA streams for parallel execution
        """
        self.device = device
        self.chunk_size = chunk_size
        self.parallel_streams = parallel_streams
        
        # Create CUDA streams
        self.streams = [torch.cuda.Stream() for _ in range(parallel_streams)]
        
        # Compile CUDA kernels
        self._compile_kernels()
        
        logger.info(f"GPU Marching Cubes initialized with {parallel_streams} streams")
        
    def _compile_kernels(self):
        """Compile custom CUDA kernels for marching cubes"""
        # CuPy kernel for parallel marching cubes
        self.mc_kernel = cp.RawKernel(r'''
        extern "C" __global__
        void marching_cubes_kernel(
            const float* sdf_grid,
            float* vertices,
            int* faces,
            int* vertex_count,
            int* face_count,
            const float iso_level,
            const int grid_size_x,
            const int grid_size_y,
            const int grid_size_z,
            const int chunk_size
        ) {
            // Thread indices
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            int idy = blockIdx.y * blockDim.y + threadIdx.y;
            int idz = blockIdx.z * blockDim.z + threadIdx.z;
            
            // Boundary check
            if (idx >= grid_size_x - 1 || idy >= grid_size_y - 1 || idz >= grid_size_z - 1)
                return;
            
            // Get cube corners
            float cube[8];
            cube[0] = sdf_grid[idx + idy * grid_size_x + idz * grid_size_x * grid_size_y];
            cube[1] = sdf_grid[(idx+1) + idy * grid_size_x + idz * grid_size_x * grid_size_y];
            cube[2] = sdf_grid[(idx+1) + (idy+1) * grid_size_x + idz * grid_size_x * grid_size_y];
            cube[3] = sdf_grid[idx + (idy+1) * grid_size_x + idz * grid_size_x * grid_size_y];
            cube[4] = sdf_grid[idx + idy * grid_size_x + (idz+1) * grid_size_x * grid_size_y];
            cube[5] = sdf_grid[(idx+1) + idy * grid_size_x + (idz+1) * grid_size_x * grid_size_y];
            cube[6] = sdf_grid[(idx+1) + (idy+1) * grid_size_x + (idz+1) * grid_size_x * grid_size_y];
            cube[7] = sdf_grid[idx + (idy+1) * grid_size_x + (idz+1) * grid_size_x * grid_size_y];
            
            // Calculate cube index
            int cube_index = 0;
            for (int i = 0; i < 8; i++) {
                if (cube[i] < iso_level)
                    cube_index |= (1 << i);
            }
            
            // Skip if cube is entirely inside or outside
            if (cube_index == 0 || cube_index == 255)
                return;
            
            // Interpolate vertices on edges
            // (Simplified version - full implementation would include all edge cases)
            
            // Atomic operations to add vertices and faces
            // (This is simplified - actual implementation would be more complex)
            int v_idx = atomicAdd(vertex_count, 3);
            if (v_idx < MAX_VERTICES) {
                vertices[v_idx * 3 + 0] = (float)idx;
                vertices[v_idx * 3 + 1] = (float)idy;
                vertices[v_idx * 3 + 2] = (float)idz;
            }
        }
        ''', 'marching_cubes_kernel')
        
        # Octree-based adaptive sampling kernel
        self.octree_kernel = cp.RawKernel(r'''
        extern "C" __global__
        void octree_sampling_kernel(
            const float* sdf_grid,
            int* octree_nodes,
            const int level,
            const int grid_size
        ) {
            int idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= grid_size * grid_size * grid_size)
                return;
                
            // Check if subdivision is needed based on SDF variation
            // (Implementation details omitted for brevity)
        }
        ''', 'octree_sampling_kernel')
        
    def extract_mesh(
        self,
        sdf_grid: torch.Tensor,
        level: float = 0.0,
        adaptive: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract mesh from SDF grid using GPU-accelerated marching cubes
        
        Args:
            sdf_grid: 3D SDF grid tensor
            level: Iso-surface level
            adaptive: Whether to use adaptive sampling
            
        Returns:
            vertices: Mesh vertices [N, 3]
            faces: Mesh faces [M, 3]
        """
        logger.info("Starting GPU mesh extraction...")
        
        # Move to GPU if needed
        if sdf_grid.device != self.device:
            sdf_grid = sdf_grid.to(self.device)
            
        grid_size = sdf_grid.shape
        
        # Build octree if using adaptive sampling
        if adaptive:
            octree = self._build_octree(sdf_grid)
        else:
            octree = None
            
        # Process in chunks for memory efficiency
        vertices_list = []
        faces_list = []
        vertex_offset = 0
        
        # Split grid into chunks
        chunks = self._split_into_chunks(sdf_grid)
        
        # Process chunks in parallel using multiple streams
        for i, chunk in enumerate(chunks):
            stream = self.streams[i % self.parallel_streams]
            
            with torch.cuda.stream(stream):
                chunk_vertices, chunk_faces = self._process_chunk(
                    chunk,
                    level,
                    octree
                )
                
                # Adjust face indices
                if len(chunk_faces) > 0:
                    chunk_faces += vertex_offset
                    vertex_offset += len(chunk_vertices)
                    
                vertices_list.append(chunk_vertices)
                faces_list.append(chunk_faces)
                
        # Synchronize streams
        for stream in self.streams:
            stream.synchronize()
            
        # Combine results
        if vertices_list:
            vertices = torch.cat(vertices_list, dim=0)
            faces = torch.cat(faces_list, dim=0) if faces_list else torch.empty((0, 3), device=self.device)
        else:
            vertices = torch.empty((0, 3), device=self.device)
            faces = torch.empty((0, 3), device=self.device)
            
        # Post-process: remove duplicate vertices
        vertices, faces = self._remove_duplicates(vertices, faces)
        
        logger.info(f"Extracted mesh: {len(vertices)} vertices, {len(faces)} faces")
        
        return vertices, faces
    
    def _build_octree(self, sdf_grid: torch.Tensor) -> dict:
        """Build octree for adaptive sampling"""
        logger.debug("Building octree...")
        
        # Convert to CuPy array for kernel execution
        sdf_cp = cp.asarray(sdf_grid.cpu().numpy())
        grid_size = sdf_grid.shape[0]
        
        # Allocate octree structure
        max_nodes = grid_size * grid_size * grid_size
        octree_nodes = cp.zeros(max_nodes, dtype=cp.int32)
        
        # Launch kernel
        threads_per_block = 256
        blocks = (max_nodes + threads_per_block - 1) // threads_per_block
        
        self.octree_kernel(
            (blocks,), (threads_per_block,),
            (sdf_cp, octree_nodes, 0, grid_size)
        )
        
        # Convert back to PyTorch
        octree = {
            'nodes': torch.from_numpy(octree_nodes.get()).to(self.device),
            'depth': 6  # Max octree depth
        }
        
        return octree
    
    def _split_into_chunks(self, sdf_grid: torch.Tensor) -> list:
        """Split SDF grid into chunks for parallel processing"""
        chunks = []
        size = sdf_grid.shape[0]
        chunk_size = self.chunk_size
        
        for x in range(0, size, chunk_size):
            for y in range(0, size, chunk_size):
                for z in range(0, size, chunk_size):
                    x_end = min(x + chunk_size + 1, size)  # +1 for overlap
                    y_end = min(y + chunk_size + 1, size)
                    z_end = min(z + chunk_size + 1, size)
                    
                    chunk = sdf_grid[x:x_end, y:y_end, z:z_end]
                    chunks.append({
                        'data': chunk,
                        'offset': (x, y, z)
                    })
                    
        return chunks
    
    def _process_chunk(
        self,
        chunk: dict,
        level: float,
        octree: Optional[dict]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process a single chunk with marching cubes"""
        chunk_data = chunk['data']
        offset = chunk['offset']
        
        # Skip empty chunks (optimization)
        if torch.all(chunk_data > level) or torch.all(chunk_data < level):
            return torch.empty((0, 3), device=self.device), torch.empty((0, 3), device=self.device, dtype=torch.long)
        
        # Convert to CuPy for kernel execution
        sdf_cp = cp.asarray(chunk_data.cpu().numpy())
        
        # Allocate output buffers
        max_vertices = chunk_data.numel() * 3
        max_faces = chunk_data.numel()
        
        vertices_cp = cp.zeros((max_vertices, 3), dtype=cp.float32)
        faces_cp = cp.zeros((max_faces, 3), dtype=cp.int32)
        vertex_count = cp.zeros(1, dtype=cp.int32)
        face_count = cp.zeros(1, dtype=cp.int32)
        
        # Launch kernel
        grid_size = chunk_data.shape
        threads = (8, 8, 8)
        blocks = (
            (grid_size[0] + threads[0] - 1) // threads[0],
            (grid_size[1] + threads[1] - 1) // threads[1],
            (grid_size[2] + threads[2] - 1) // threads[2]
        )
        
        # Execute marching cubes kernel
        # (Simplified call - actual implementation would pass all parameters)
        self.mc_kernel(
            blocks, threads,
            (sdf_cp, vertices_cp, faces_cp, vertex_count, face_count,
             level, grid_size[0], grid_size[1], grid_size[2], self.chunk_size)
        )
        
        # Get actual counts
        n_vertices = int(vertex_count.get()[0])
        n_faces = int(face_count.get()[0])
        
        # Convert back to PyTorch
        if n_vertices > 0:
            vertices = torch.from_numpy(vertices_cp[:n_vertices].get()).to(self.device)
            # Add chunk offset
            vertices += torch.tensor(offset, device=self.device, dtype=torch.float32)
        else:
            vertices = torch.empty((0, 3), device=self.device)
            
        if n_faces > 0:
            faces = torch.from_numpy(faces_cp[:n_faces].get()).to(self.device, dtype=torch.long)
        else:
            faces = torch.empty((0, 3), device=self.device, dtype=torch.long)
            
        return vertices, faces
    
    def _remove_duplicates(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        tolerance: float = 1e-6
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Remove duplicate vertices and update face indices"""
        if len(vertices) == 0:
            return vertices, faces
            
        # Use torch.unique for GPU-accelerated deduplication
        unique_vertices, inverse_indices = torch.unique(
            vertices,
            return_inverse=True,
            dim=0
        )
        
        # Update face indices
        if len(faces) > 0:
            faces = inverse_indices[faces]
            
        return unique_vertices, faces
    
    def benchmark(self, grid_sizes: list = [128, 160, 192, 256]) -> dict:
        """Benchmark performance on different grid sizes"""
        results = {}
        
        for size in grid_sizes:
            logger.info(f"Benchmarking grid size {size}...")
            
            # Create test SDF grid (sphere)
            sdf_grid = self._create_test_sdf(size)
            
            # Warm up
            _ = self.extract_mesh(sdf_grid)
            torch.cuda.synchronize()
            
            # Measure time
            import time
            times = []
            
            for _ in range(5):
                start = time.time()
                vertices, faces = self.extract_mesh(sdf_grid)
                torch.cuda.synchronize()
                times.append(time.time() - start)
                
            results[size] = {
                'avg_time': np.mean(times),
                'std_time': np.std(times),
                'num_vertices': len(vertices),
                'num_faces': len(faces)
            }
            
            logger.info(f"Size {size}: {results[size]['avg_time']:.3f}s, "
                       f"{results[size]['num_vertices']} vertices, "
                       f"{results[size]['num_faces']} faces")
            
        return results
    
    def _create_test_sdf(self, size: int) -> torch.Tensor:
        """Create test SDF grid (sphere)"""
        x = torch.linspace(-1, 1, size, device=self.device)
        y = torch.linspace(-1, 1, size, device=self.device)
        z = torch.linspace(-1, 1, size, device=self.device)
        
        xx, yy, zz = torch.meshgrid(x, y, z, indexing='ij')
        
        # Sphere SDF
        radius = 0.5
        sdf = torch.sqrt(xx**2 + yy**2 + zz**2) - radius
        
        return sdf


if __name__ == "__main__":
    # Test GPU marching cubes
    logging.basicConfig(level=logging.INFO)
    
    device = torch.device("cuda:0")
    gpu_mc = GPUMarchingCubes(device)
    
    # Benchmark
    results = gpu_mc.benchmark()
    
    print("\nBenchmark Results:")
    for size, metrics in results.items():
        print(f"Grid size {size}:")
        print(f"  Time: {metrics['avg_time']:.3f} ± {metrics['std_time']:.3f}s")
        print(f"  Vertices: {metrics['num_vertices']}")
        print(f"  Faces: {metrics['num_faces']}")