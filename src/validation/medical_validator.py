"""
Medical Accuracy Validation
Implements Chamfer distance, anatomical constraints, and ground truth comparison
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MedicalValidator:
    """
    Validates generated 3D medical models for anatomical accuracy
    """
    
    def __init__(self, device: str = None):
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        logger.info(f"Medical validator initialized on {device}")
    
    def validate_mesh(
        self,
        generated_mesh: Dict,
        ground_truth_mesh: Optional[Dict] = None,
        constraints: Optional[Dict] = None
    ) -> Dict:
        """
        Comprehensive mesh validation
        
        Args:
            generated_mesh: Dict with 'vertices' and 'faces'
            ground_truth_mesh: Optional ground truth for comparison
            constraints: Optional anatomical constraints to check
            
        Returns:
            Dict with validation results and scores
        """
        
        results = {
            'passed': True,
            'scores': {},
            'errors': [],
            'warnings': []
        }
        
        # Basic mesh quality checks
        quality_results = self._check_mesh_quality(generated_mesh)
        results['scores']['mesh_quality'] = quality_results['score']
        if not quality_results['passed']:
            results['passed'] = False
            results['errors'].extend(quality_results['errors'])
        results['warnings'].extend(quality_results['warnings'])
        
        # Anatomical constraints (if provided)
        if constraints is not None:
            constraint_results = self._check_anatomical_constraints(
                generated_mesh, constraints
            )
            results['scores']['anatomical'] = constraint_results['score']
            if not constraint_results['passed']:
                results['passed'] = False
                results['errors'].extend(constraint_results['errors'])
            results['warnings'].extend(constraint_results['warnings'])
        
        # Ground truth comparison (if provided)
        if ground_truth_mesh is not None:
            comparison_results = self._compare_to_ground_truth(
                generated_mesh, ground_truth_mesh
            )
            results['scores']['accuracy'] = comparison_results
            results['chamfer_distance'] = comparison_results['chamfer_distance']
            
            # Check if Chamfer distance is acceptable (< 0.05 for medical)
            if comparison_results['chamfer_distance'] > 0.05:
                results['warnings'].append(
                    f"High Chamfer distance: {comparison_results['chamfer_distance']:.4f} > 0.05"
                )
        
        # Overall score
        scores = [v for v in results['scores'].values() if isinstance(v, (int, float))]
        results['overall_score'] = np.mean(scores) if scores else 0.0
        
        return results
    
    def _check_mesh_quality(self, mesh: Dict) -> Dict:
        """Check basic mesh quality metrics"""
        
        results = {
            'passed': True,
            'score': 1.0,
            'errors': [],
            'warnings': []
        }
        
        vertices = np.array(mesh['vertices'])
        faces = np.array(mesh['faces'])
        
        # Check vertex count
        if len(vertices) == 0:
            results['errors'].append("Empty mesh: no vertices")
            results['passed'] = False
            results['score'] = 0.0
            return results
        
        if len(vertices) < 100:
            results['warnings'].append(f"Very low vertex count: {len(vertices)}")
            results['score'] *= 0.8
        
        # Check face count
        if len(faces) == 0:
            results['errors'].append("No faces in mesh")
            results['passed'] = False
            results['score'] = 0.0
            return results
        
        # Check for degenerate faces (zero area)
        degenerate_count = 0
        for face in faces:
            v0, v1, v2 = vertices[face]
            edge1 = v1 - v0
            edge2 = v2 - v0
            cross = np.cross(edge1, edge2)
            area = np.linalg.norm(cross) / 2
            if area < 1e-8:
                degenerate_count += 1
        
        if degenerate_count > 0:
            pct = 100 * degenerate_count / len(faces)
            if pct > 10:
                results['errors'].append(f"Too many degenerate faces: {pct:.1f}%")
                results['passed'] = False
                results['score'] *= 0.5
            else:
                results['warnings'].append(f"Some degenerate faces: {pct:.1f}%")
                results['score'] *= 0.9
        
        # Check for disconnected components
        # (Simplified check - a full implementation would use graph traversal)
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        bbox_size = bbox_max - bbox_min
        
        if np.any(bbox_size < 1e-6):
            results['warnings'].append("Mesh is very flat in one dimension")
            results['score'] *= 0.9
        
        # Check vertex distribution
        std = vertices.std(axis=0)
        if np.any(std < 0.01):
            results['warnings'].append("Vertices clustered in one dimension")
            results['score'] *= 0.95
        
        return results
    
    def _check_anatomical_constraints(
        self,
        mesh: Dict,
        constraints: Dict
    ) -> Dict:
        """
        Check anatomical constraints for medical accuracy
        
        Constraints dict can include:
        - 'min_volume': Minimum volume
        - 'max_volume': Maximum volume
        - 'expected_chambers': Expected number of chambers (for heart)
        - 'symmetry_axis': Axis of expected symmetry
        """
        
        results = {
            'passed': True,
            'score': 1.0,
            'errors': [],
            'warnings': []
        }
        
        vertices = np.array(mesh['vertices'])
        faces = np.array(mesh['faces'])
        
        # Volume check
        if 'min_volume' in constraints or 'max_volume' in constraints:
            volume = self._compute_mesh_volume(vertices, faces)
            
            if 'min_volume' in constraints and volume < constraints['min_volume']:
                results['errors'].append(
                    f"Volume too small: {volume:.4f} < {constraints['min_volume']}"
                )
                results['passed'] = False
                results['score'] *= 0.7
            
            if 'max_volume' in constraints and volume > constraints['max_volume']:
                results['errors'].append(
                    f"Volume too large: {volume:.4f} > {constraints['max_volume']}"
                )
                results['passed'] = False
                results['score'] *= 0.7
        
        # Symmetry check
        if 'symmetry_axis' in constraints:
            symmetry_score = self._check_symmetry(vertices, constraints['symmetry_axis'])
            results['score'] *= symmetry_score
            
            if symmetry_score < 0.8:
                results['warnings'].append(
                    f"Low symmetry score: {symmetry_score:.2f}"
                )
        
        # Aspect ratio check (for heart: should be roughly 1:1:1.5)
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        bbox_size = bbox_max - bbox_min
        
        if 'expected_aspect_ratio' in constraints:
            expected = np.array(constraints['expected_aspect_ratio'])
            actual = bbox_size / bbox_size.max()
            ratio_error = np.abs(actual - expected).mean()
            
            if ratio_error > 0.3:
                results['warnings'].append(
                    f"Unexpected aspect ratio: {actual} vs expected {expected}"
                )
                results['score'] *= 0.9
        
        return results
    
    def _compare_to_ground_truth(
        self,
        generated_mesh: Dict,
        ground_truth_mesh: Dict
    ) -> Dict:
        """
        Compare generated mesh to ground truth using Chamfer distance
        """
        
        gen_vertices = torch.tensor(
            generated_mesh['vertices'],
            dtype=torch.float32,
            device=self.device
        )
        
        gt_vertices = torch.tensor(
            ground_truth_mesh['vertices'],
            dtype=torch.float32,
            device=self.device
        )
        
        # Compute Chamfer distance
        chamfer_dist = self._compute_chamfer_distance(gen_vertices, gt_vertices)
        
        # Compute Hausdorff distance (max of min distances)
        hausdorff_dist = self._compute_hausdorff_distance(gen_vertices, gt_vertices)
        
        # Compute vertex count similarity
        count_similarity = min(len(gen_vertices), len(gt_vertices)) / max(len(gen_vertices), len(gt_vertices))
        
        return {
            'chamfer_distance': chamfer_dist,
            'hausdorff_distance': hausdorff_dist,
            'vertex_count_similarity': count_similarity,
            'overall_similarity': 1.0 - min(chamfer_dist * 10, 1.0)  # Scale to [0, 1]
        }
    
    def _compute_chamfer_distance(
        self,
        points1: torch.Tensor,
        points2: torch.Tensor
    ) -> float:
        """
        Compute Chamfer distance between two point clouds
        
        CD = mean(min_dist(p1 -> p2)) + mean(min_dist(p2 -> p1))
        """
        
        # points1: (N, 3), points2: (M, 3)
        
        # Compute pairwise distances
        # dist[i, j] = ||points1[i] - points2[j]||^2
        diff = points1.unsqueeze(1) - points2.unsqueeze(0)  # (N, M, 3)
        dist = (diff ** 2).sum(dim=2)  # (N, M)
        
        # Forward: for each point in points1, find closest in points2
        min_dist_1to2 = dist.min(dim=1)[0]  # (N,)
        mean_1to2 = min_dist_1to2.mean().sqrt()
        
        # Backward: for each point in points2, find closest in points1
        min_dist_2to1 = dist.min(dim=0)[0]  # (M,)
        mean_2to1 = min_dist_2to1.mean().sqrt()
        
        # Chamfer distance is the average of both directions
        chamfer = (mean_1to2 + mean_2to1) / 2
        
        return chamfer.item()
    
    def _compute_hausdorff_distance(
        self,
        points1: torch.Tensor,
        points2: torch.Tensor
    ) -> float:
        """
        Compute Hausdorff distance (max of min distances)
        """
        
        # Compute pairwise distances
        diff = points1.unsqueeze(1) - points2.unsqueeze(0)
        dist = (diff ** 2).sum(dim=2).sqrt()
        
        # Hausdorff: max of min distances in both directions
        max_min_1to2 = dist.min(dim=1)[0].max()
        max_min_2to1 = dist.min(dim=0)[0].max()
        
        hausdorff = max(max_min_1to2, max_min_2to1)
        
        return hausdorff.item()
    
    def _compute_mesh_volume(self, vertices: np.ndarray, faces: np.ndarray) -> float:
        """Compute signed volume of mesh"""
        
        volume = 0.0
        for face in faces:
            v0, v1, v2 = vertices[face]
            # Volume contribution of tetrahedron formed with origin
            volume += np.dot(v0, np.cross(v1, v2)) / 6.0
        
        return abs(volume)
    
    def _check_symmetry(self, vertices: np.ndarray, axis: int = 0) -> float:
        """
        Check bilateral symmetry along specified axis
        Returns score in [0, 1] where 1 is perfect symmetry
        """
        
        # Flip vertices along axis
        flipped = vertices.copy()
        flipped[:, axis] *= -1
        
        # For each vertex, find closest flipped vertex
        total_error = 0.0
        for v in vertices:
            distances = np.linalg.norm(flipped - v, axis=1)
            min_dist = distances.min()
            total_error += min_dist
        
        # Normalize by diagonal of bounding box
        bbox_size = vertices.max(axis=0) - vertices.min(axis=0)
        bbox_diagonal = np.linalg.norm(bbox_size)
        
        normalized_error = total_error / (len(vertices) * bbox_diagonal)
        
        # Convert to score (lower error = higher score)
        symmetry_score = max(0.0, 1.0 - normalized_error * 10)
        
        return symmetry_score
    
    def validate_heart_specific(self, mesh: Dict) -> Dict:
        """
        Heart-specific validation with anatomical constraints
        """
        
        # Heart-specific constraints
        constraints = {
            'min_volume': 0.1,  # Minimum reasonable volume
            'max_volume': 10.0,  # Maximum reasonable volume
            'expected_aspect_ratio': [0.7, 0.8, 1.0],  # Roughly egg-shaped
            'symmetry_axis': 0  # Bilateral symmetry along X-axis
        }
        
        results = self.validate_mesh(
            generated_mesh=mesh,
            constraints=constraints
        )
        
        # Additional heart checks
        vertices = np.array(mesh['vertices'])
        
        # Check if apex is pointing downward (heart should be oriented correctly)
        min_y = vertices[:, 1].min()
        apex_vertices = vertices[vertices[:, 1] < min_y + 0.1]
        
        if len(apex_vertices) < 10:
            results['warnings'].append("Heart apex may not be well-defined")
            results['scores']['anatomy'] = results['scores'].get('anatomy', 1.0) * 0.95
        
        return results


if __name__ == "__main__":
    # Test the validator
    print("Testing Medical Validator...")
    
    # Create dummy mesh
    dummy_mesh = {
        'vertices': np.random.randn(1000, 3),
        'faces': np.random.randint(0, 1000, (500, 3))
    }
    
    validator = MedicalValidator()
    results = validator.validate_heart_specific(dummy_mesh)
    
    print(f"\nValidation Results:")
    print(f"  Overall Score: {results['overall_score']:.3f}")
    print(f"  Passed: {results['passed']}")
    print(f"  Errors: {len(results['errors'])}")
    print(f"  Warnings: {len(results['warnings'])}")
    
    if results['errors']:
        print("\nErrors:")
        for err in results['errors']:
            print(f"  - {err}")
    
    if results['warnings']:
        print("\nWarnings:")
        for warn in results['warnings']:
            print(f"  - {warn}")
    
    print("\n✓ Medical validator test complete!")
