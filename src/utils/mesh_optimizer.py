"""
Mesh Optimization Utilities for Text2FBX Pipeline
Implements smoothing, decimation, and refinement algorithms
"""

import torch
import numpy as np
import trimesh
import logging
from typing import Dict, Optional, Tuple, Any
from scipy import sparse
from scipy.sparse.linalg import eigsh
import pymeshlab

logger = logging.getLogger(__name__)


class MeshOptimizer:
    """Mesh optimization and post-processing utilities"""
    
    def __init__(
        self,
        device: torch.device = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize mesh optimizer
        
        Args:
            device: Torch device
            config: Configuration dictionary
        """
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Default configuration
        self.config = config if config else {
            "smoothing": {
                "method": "taubin",
                "iterations": 5,
                "lambda_factor": 0.5,
                "mu_factor": -0.53
            },
            "decimation": {
                "target_faces": 30000,
                "preserve_boundaries": True,
                "preserve_topology": True
            },
            "refinement": {
                "use_laplacian": True,
                "eigenvectors": 24,
                "iterations": 20
            },
            "uv_mapping": {
                "method": "xatlas",
                "chart_padding": 2,
                "max_charts": 50,
                "texture_size": 2048
            }
        }
        
        logger.info("Mesh optimizer initialized")
        
    def optimize(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        target_faces: int = 30000,
        texture_resolution: int = 2048
    ) -> Dict[str, Any]:
        """
        Optimize mesh with full post-processing pipeline
        
        Args:
            vertices: Vertex positions [N, 3]
            faces: Face indices [M, 3]
            target_faces: Target number of faces after decimation
            texture_resolution: Resolution for texture mapping
            
        Returns:
            Dictionary with optimized mesh data
        """
        logger.info(f"Optimizing mesh with {len(vertices)} vertices and {len(faces)} faces")
        
        # Convert to numpy for processing
        vertices_np = vertices.cpu().numpy() if isinstance(vertices, torch.Tensor) else vertices
        faces_np = faces.cpu().numpy() if isinstance(faces, torch.Tensor) else faces
        
        # Create trimesh object
        mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np)
        
        # Step 1: Clean mesh
        mesh = self._clean_mesh(mesh)
        
        # Step 2: Smooth mesh
        if self.config["smoothing"]["method"] == "taubin":
            mesh = self._taubin_smooth(mesh)
        elif self.config["smoothing"]["method"] == "laplacian":
            mesh = self._laplacian_smooth(mesh)
            
        # Step 3: Decimate if needed
        if len(mesh.faces) > target_faces:
            mesh = self._decimate_mesh(mesh, target_faces)
            
        # Step 4: Refine mesh
        if self.config["refinement"]["use_laplacian"]:
            mesh = self._laplacian_refinement(mesh)
            
        # Step 5: Generate UV mapping
        uv_coords = self._generate_uv_mapping(mesh, texture_resolution)
        
        # Step 6: Compute normals
        mesh.vertex_normals  # This triggers normal computation
        
        # Convert back to torch tensors
        result = {
            "vertices": torch.from_numpy(mesh.vertices).float().to(self.device),
            "faces": torch.from_numpy(mesh.faces).long().to(self.device),
            "normals": torch.from_numpy(mesh.vertex_normals).float().to(self.device),
            "uv_coords": uv_coords,
            "texture_size": texture_resolution,
            "statistics": {
                "num_vertices": len(mesh.vertices),
                "num_faces": len(mesh.faces),
                "bounds": mesh.bounds.tolist(),
                "extents": mesh.extents.tolist(),
                "is_watertight": mesh.is_watertight,
                "is_valid": mesh.is_valid
            }
        }
        
        logger.info(f"Optimization complete: {result['statistics']['num_faces']} faces")
        
        return result
        
    def _clean_mesh(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Clean mesh by removing degenerate faces and duplicate vertices
        
        Args:
            mesh: Input mesh
            
        Returns:
            Cleaned mesh
        """
        # Remove duplicate vertices
        mesh.merge_vertices()
        
        # Remove degenerate faces
        mesh.remove_degenerate_faces()
        
        # Remove unreferenced vertices
        mesh.remove_unreferenced_vertices()
        
        # Fill holes if any
        if not mesh.is_watertight:
            mesh.fill_holes()
            
        return mesh
        
    def _taubin_smooth(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Apply Taubin smoothing to preserve volume
        
        Args:
            mesh: Input mesh
            
        Returns:
            Smoothed mesh
        """
        vertices = mesh.vertices.copy()
        faces = mesh.faces
        
        # Get mesh connectivity
        edges = mesh.edges_unique
        
        # Build vertex adjacency
        adjacency = {i: set() for i in range(len(vertices))}
        for edge in edges:
            adjacency[edge[0]].add(edge[1])
            adjacency[edge[1]].add(edge[0])
            
        lambda_factor = self.config["smoothing"]["lambda_factor"]
        mu_factor = self.config["smoothing"]["mu_factor"]
        iterations = self.config["smoothing"]["iterations"]
        
        for _ in range(iterations):
            # Lambda step (smoothing)
            new_vertices = vertices.copy()
            for i, neighbors in adjacency.items():
                if neighbors:
                    neighbor_avg = vertices[list(neighbors)].mean(axis=0)
                    new_vertices[i] = vertices[i] + lambda_factor * (neighbor_avg - vertices[i])
            vertices = new_vertices
            
            # Mu step (un-shrinking)
            new_vertices = vertices.copy()
            for i, neighbors in adjacency.items():
                if neighbors:
                    neighbor_avg = vertices[list(neighbors)].mean(axis=0)
                    new_vertices[i] = vertices[i] + mu_factor * (neighbor_avg - vertices[i])
            vertices = new_vertices
            
        mesh.vertices = vertices
        return mesh
        
    def _laplacian_smooth(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Apply Laplacian smoothing
        
        Args:
            mesh: Input mesh
            
        Returns:
            Smoothed mesh
        """
        # Use trimesh built-in smoothing
        mesh = mesh.smoothed()
        return mesh
        
    def _decimate_mesh(self, mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
        """
        Decimate mesh using quadric error metrics
        
        Args:
            mesh: Input mesh
            target_faces: Target number of faces
            
        Returns:
            Decimated mesh
        """
        if len(mesh.faces) <= target_faces:
            return mesh
            
        try:
            # Use pymeshlab for decimation if available
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=mesh.vertices, face_matrix=mesh.faces))
            
            # Quadric edge collapse decimation
            ms.meshing_decimation_quadric_edge_collapse(
                targetfacenum=target_faces,
                preserveboundary=self.config["decimation"]["preserve_boundaries"],
                preservetopology=self.config["decimation"]["preserve_topology"]
            )
            
            # Get decimated mesh
            decimated = ms.current_mesh()
            mesh = trimesh.Trimesh(
                vertices=decimated.vertex_matrix(),
                faces=decimated.face_matrix()
            )
            
        except Exception as e:
            logger.warning(f"PyMeshLab decimation failed: {e}. Using trimesh simplify.")
            # Fallback to trimesh simplification
            mesh = mesh.simplify_quadric_decimation(target_faces)
            
        return mesh
        
    def _laplacian_refinement(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Apply Laplacian eigenfunction refinement
        
        Args:
            mesh: Input mesh
            
        Returns:
            Refined mesh
        """
        vertices = mesh.vertices
        faces = mesh.faces
        
        # Compute Laplacian matrix
        L = self._compute_laplacian_matrix(vertices, faces)
        
        # Compute eigenvectors
        num_eigenvectors = min(self.config["refinement"]["eigenvectors"], len(vertices) - 2)
        
        try:
            # Get smallest eigenvalues and eigenvectors
            eigenvalues, eigenvectors = eigsh(L, k=num_eigenvectors, which='SM')
            
            # Project vertices onto eigenspace
            projected = vertices @ eigenvectors
            
            # Refine in eigenspace
            for _ in range(self.config["refinement"]["iterations"]):
                # Simple smoothing in eigenspace
                projected = 0.9 * projected + 0.1 * projected.mean(axis=0)
                
            # Project back
            vertices = projected @ eigenvectors.T
            
            mesh.vertices = vertices
            
        except Exception as e:
            logger.warning(f"Laplacian refinement failed: {e}")
            
        return mesh
        
    def _compute_laplacian_matrix(
        self,
        vertices: np.ndarray,
        faces: np.ndarray
    ) -> sparse.csr_matrix:
        """
        Compute Laplacian matrix for mesh
        
        Args:
            vertices: Vertex positions
            faces: Face indices
            
        Returns:
            Sparse Laplacian matrix
        """
        n_vertices = len(vertices)
        
        # Build adjacency matrix
        rows = []
        cols = []
        data = []
        
        for face in faces:
            for i in range(3):
                v1 = face[i]
                v2 = face[(i + 1) % 3]
                rows.extend([v1, v2])
                cols.extend([v2, v1])
                data.extend([1, 1])
                
        # Create sparse adjacency matrix
        A = sparse.coo_matrix(
            (data, (rows, cols)),
            shape=(n_vertices, n_vertices)
        ).tocsr()
        
        # Compute degree matrix
        D = sparse.diags(A.sum(axis=1).A1)
        
        # Laplacian matrix L = D - A
        L = D - A
        
        return L
        
    def _generate_uv_mapping(
        self,
        mesh: trimesh.Trimesh,
        texture_size: int
    ) -> torch.Tensor:
        """
        Generate UV mapping for mesh
        
        Args:
            mesh: Input mesh
            texture_size: Texture resolution
            
        Returns:
            UV coordinates tensor
        """
        try:
            # Try using xatlas if available
            import xatlas
            
            # Pack UV charts
            vmapping, indices, uvs = xatlas.parametrize(
                mesh.vertices,
                mesh.faces
            )
            
            # Convert to tensor
            uv_coords = torch.from_numpy(uvs).float().to(self.device)
            
        except ImportError:
            logger.warning("xatlas not available. Using simple spherical mapping.")
            # Fallback to simple spherical mapping
            uv_coords = self._spherical_uv_mapping(mesh.vertices)
            uv_coords = torch.from_numpy(uv_coords).float().to(self.device)
            
        return uv_coords
        
    def _spherical_uv_mapping(self, vertices: np.ndarray) -> np.ndarray:
        """
        Simple spherical UV mapping
        
        Args:
            vertices: Vertex positions
            
        Returns:
            UV coordinates
        """
        # Center vertices
        centered = vertices - vertices.mean(axis=0)
        
        # Convert to spherical coordinates
        r = np.linalg.norm(centered, axis=1)
        theta = np.arctan2(centered[:, 1], centered[:, 0])
        phi = np.arccos(centered[:, 2] / (r + 1e-8))
        
        # Map to UV space
        u = (theta + np.pi) / (2 * np.pi)
        v = phi / np.pi
        
        uv_coords = np.stack([u, v], axis=1)
        
        return uv_coords
        
    def apply_subdivision(
        self,
        mesh: trimesh.Trimesh,
        iterations: int = 1
    ) -> trimesh.Trimesh:
        """
        Apply Loop subdivision to increase mesh resolution
        
        Args:
            mesh: Input mesh
            iterations: Number of subdivision iterations
            
        Returns:
            Subdivided mesh
        """
        for _ in range(iterations):
            mesh = mesh.subdivide()
            
        return mesh
        
    def compute_mesh_quality_metrics(self, mesh: trimesh.Trimesh) -> Dict[str, float]:
        """
        Compute various mesh quality metrics
        
        Args:
            mesh: Input mesh
            
        Returns:
            Dictionary of quality metrics
        """
        # Compute face areas
        face_areas = mesh.area_faces
        
        # Compute edge lengths
        edges = mesh.vertices[mesh.edges]
        edge_lengths = np.linalg.norm(edges[:, 0] - edges[:, 1], axis=1)
        
        metrics = {
            "total_area": mesh.area,
            "total_volume": mesh.volume if mesh.is_watertight else 0,
            "mean_face_area": face_areas.mean(),
            "std_face_area": face_areas.std(),
            "mean_edge_length": edge_lengths.mean(),
            "std_edge_length": edge_lengths.std(),
            "aspect_ratio": mesh.extents.max() / (mesh.extents.min() + 1e-8),
            "euler_characteristic": mesh.euler_number,
            "is_watertight": mesh.is_watertight,
            "is_valid": mesh.is_valid
        }
        
        return metrics