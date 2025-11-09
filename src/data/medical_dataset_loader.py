"""
Medical Dataset Loader
Supports ShapeNet Medical, VESSEL12, and other medical imaging datasets
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MedicalDatasetLoader:
    """
    Loader for medical 3D datasets with preprocessing
    """
    
    def __init__(self, data_root: str = "data/medical"):
        self.data_root = Path(data_root)
        self.data_root.mkdir(parents=True, exist_ok=True)
        
        self.datasets = {
            'shapenet_medical': self.data_root / 'shapenet_medical',
            'vessel12': self.data_root / 'vessel12',
            'custom': self.data_root / 'custom'
        }
        
        logger.info(f"Medical dataset loader initialized at {self.data_root}")
    
    def list_available_datasets(self) -> Dict[str, Dict]:
        """List all available datasets"""
        
        available = {}
        
        for name, path in self.datasets.items():
            if path.exists():
                # Count meshes
                obj_files = list(path.glob("**/*.obj"))
                stl_files = list(path.glob("**/*.stl"))
                ply_files = list(path.glob("**/*.ply"))
                
                total = len(obj_files) + len(stl_files) + len(ply_files)
                
                available[name] = {
                    'path': str(path),
                    'mesh_count': total,
                    'formats': {
                        'obj': len(obj_files),
                        'stl': len(stl_files),
                        'ply': len(ply_files)
                    }
                }
        
        return available
    
    def load_shapenet_medical(
        self,
        category: str = 'heart',
        split: str = 'all',
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        Load ShapeNet Medical heart models
        
        Args:
            category: Organ category ('heart', 'liver', etc.)
            split: Dataset split ('train', 'val', 'test', 'all')
            max_samples: Maximum number of samples to load
            
        Returns:
            List of dicts with mesh data and metadata
        """
        
        dataset_path = self.datasets['shapenet_medical']
        
        if not dataset_path.exists():
            logger.warning(f"ShapeNet Medical not found at {dataset_path}")
            logger.info("Download instructions:")
            logger.info("  1. Visit https://shapenet.org/")
            logger.info("  2. Request access to ShapeNet Medical")
            logger.info(f"  3. Extract to {dataset_path}")
            return []
        
        # Look for meshes in category directory
        category_path = dataset_path / category
        if not category_path.exists():
            logger.warning(f"Category '{category}' not found in ShapeNet Medical")
            return []
        
        # Load mesh files
        meshes = []
        mesh_files = list(category_path.glob("**/*.obj"))
        
        if split != 'all':
            # Load split file if exists
            split_file = dataset_path / f"{split}.txt"
            if split_file.exists():
                with open(split_file) as f:
                    split_ids = set(f.read().strip().split('\n'))
                mesh_files = [f for f in mesh_files if f.stem in split_ids]
        
        # Limit samples
        if max_samples:
            mesh_files = mesh_files[:max_samples]
        
        logger.info(f"Loading {len(mesh_files)} meshes from ShapeNet Medical/{category}")
        
        for mesh_file in mesh_files:
            try:
                mesh_data = self._load_obj_file(mesh_file)
                meshes.append({
                    'mesh': mesh_data,
                    'category': category,
                    'id': mesh_file.stem,
                    'source': 'shapenet_medical',
                    'path': str(mesh_file)
                })
            except Exception as e:
                logger.warning(f"Failed to load {mesh_file}: {e}")
        
        logger.info(f"✓ Loaded {len(meshes)} meshes")
        return meshes
    
    def load_vessel12(
        self,
        split: str = 'all',
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        Load VESSEL12 cardiovascular structures
        
        Args:
            split: Dataset split
            max_samples: Maximum number of samples
            
        Returns:
            List of mesh data
        """
        
        dataset_path = self.datasets['vessel12']
        
        if not dataset_path.exists():
            logger.warning(f"VESSEL12 not found at {dataset_path}")
            logger.info("Download instructions:")
            logger.info("  1. Visit http://vessel12.grand-challenge.org/")
            logger.info("  2. Download the challenge data")
            logger.info(f"  3. Extract to {dataset_path}")
            return []
        
        # Load mesh files
        meshes = []
        mesh_files = list(dataset_path.glob("**/*.obj")) + \
                     list(dataset_path.glob("**/*.stl"))
        
        if max_samples:
            mesh_files = mesh_files[:max_samples]
        
        logger.info(f"Loading {len(mesh_files)} meshes from VESSEL12")
        
        for mesh_file in mesh_files:
            try:
                if mesh_file.suffix == '.obj':
                    mesh_data = self._load_obj_file(mesh_file)
                elif mesh_file.suffix == '.stl':
                    mesh_data = self._load_stl_file(mesh_file)
                else:
                    continue
                
                meshes.append({
                    'mesh': mesh_data,
                    'category': 'vessel',
                    'id': mesh_file.stem,
                    'source': 'vessel12',
                    'path': str(mesh_file)
                })
            except Exception as e:
                logger.warning(f"Failed to load {mesh_file}: {e}")
        
        logger.info(f"✓ Loaded {len(meshes)} meshes")
        return meshes
    
    def load_custom_dataset(
        self,
        dataset_dir: str,
        category: str = 'custom',
        max_samples: Optional[int] = None
    ) -> List[Dict]:
        """
        Load custom dataset from directory
        
        Args:
            dataset_dir: Path to custom dataset
            category: Category label
            max_samples: Maximum samples to load
            
        Returns:
            List of mesh data
        """
        
        dataset_path = Path(dataset_dir)
        
        if not dataset_path.exists():
            logger.error(f"Custom dataset not found: {dataset_path}")
            return []
        
        # Find all mesh files
        mesh_files = []
        for ext in ['*.obj', '*.stl', '*.ply']:
            mesh_files.extend(list(dataset_path.glob(f"**/{ext}")))
        
        if max_samples:
            mesh_files = mesh_files[:max_samples]
        
        logger.info(f"Loading {len(mesh_files)} meshes from custom dataset")
        
        meshes = []
        for mesh_file in mesh_files:
            try:
                if mesh_file.suffix == '.obj':
                    mesh_data = self._load_obj_file(mesh_file)
                elif mesh_file.suffix == '.stl':
                    mesh_data = self._load_stl_file(mesh_file)
                elif mesh_file.suffix == '.ply':
                    mesh_data = self._load_ply_file(mesh_file)
                else:
                    continue
                
                meshes.append({
                    'mesh': mesh_data,
                    'category': category,
                    'id': mesh_file.stem,
                    'source': 'custom',
                    'path': str(mesh_file)
                })
            except Exception as e:
                logger.warning(f"Failed to load {mesh_file}: {e}")
        
        logger.info(f"✓ Loaded {len(meshes)} meshes")
        return meshes
    
    def _load_obj_file(self, filepath: Path) -> Dict:
        """Load OBJ file"""
        
        vertices = []
        faces = []
        
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('v '):
                    # Vertex
                    parts = line.strip().split()
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith('f '):
                    # Face
                    parts = line.strip().split()[1:]
                    # Handle different face formats (v, v/vt, v/vt/vn, v//vn)
                    face = []
                    for part in parts:
                        vertex_idx = int(part.split('/')[0]) - 1  # OBJ is 1-indexed
                        face.append(vertex_idx)
                    if len(face) >= 3:
                        # Triangulate if needed
                        for i in range(1, len(face) - 1):
                            faces.append([face[0], face[i], face[i+1]])
        
        return {
            'vertices': np.array(vertices, dtype=np.float32),
            'faces': np.array(faces, dtype=np.int32)
        }
    
    def _load_stl_file(self, filepath: Path) -> Dict:
        """Load STL file (binary or ASCII)"""
        
        try:
            import struct
            
            with open(filepath, 'rb') as f:
                # Check if binary STL
                header = f.read(80)
                num_triangles = struct.unpack('I', f.read(4))[0]
                
                vertices_list = []
                faces = []
                vertex_map = {}
                
                for i in range(num_triangles):
                    # Normal (skip)
                    f.read(12)
                    
                    # 3 vertices
                    triangle = []
                    for j in range(3):
                        v = struct.unpack('fff', f.read(12))
                        
                        # Deduplicate vertices
                        v_key = tuple(np.round(v, 6))
                        if v_key not in vertex_map:
                            vertex_map[v_key] = len(vertices_list)
                            vertices_list.append(v)
                        
                        triangle.append(vertex_map[v_key])
                    
                    faces.append(triangle)
                    
                    # Attribute byte count (skip)
                    f.read(2)
                
                return {
                    'vertices': np.array(vertices_list, dtype=np.float32),
                    'faces': np.array(faces, dtype=np.int32)
                }
                
        except Exception as e:
            logger.error(f"Failed to load STL file: {e}")
            raise
    
    def _load_ply_file(self, filepath: Path) -> Dict:
        """Load PLY file (simplified - only handles ASCII format)"""
        
        vertices = []
        faces = []
        
        reading_vertices = False
        reading_faces = False
        num_vertices = 0
        num_faces = 0
        vertex_count = 0
        face_count = 0
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                
                if line.startswith('element vertex'):
                    num_vertices = int(line.split()[-1])
                elif line.startswith('element face'):
                    num_faces = int(line.split()[-1])
                elif line == 'end_header':
                    reading_vertices = True
                elif reading_vertices and vertex_count < num_vertices:
                    parts = line.split()
                    vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    vertex_count += 1
                    if vertex_count == num_vertices:
                        reading_vertices = False
                        reading_faces = True
                elif reading_faces and face_count < num_faces:
                    parts = line.split()
                    n_verts = int(parts[0])
                    face = [int(parts[i+1]) for i in range(n_verts)]
                    # Triangulate if needed
                    if len(face) >= 3:
                        for i in range(1, len(face) - 1):
                            faces.append([face[0], face[i], face[i+1]])
                    face_count += 1
        
        return {
            'vertices': np.array(vertices, dtype=np.float32),
            'faces': np.array(faces, dtype=np.int32)
        }
    
    def preprocess_mesh(
        self,
        mesh: Dict,
        normalize: bool = True,
        center: bool = True,
        scale_to_unit: bool = True
    ) -> Dict:
        """
        Preprocess mesh for training/evaluation
        
        Args:
            mesh: Mesh data dict
            normalize: Normalize to unit scale
            center: Center at origin
            scale_to_unit: Scale to unit bounding box
            
        Returns:
            Preprocessed mesh
        """
        
        vertices = mesh['vertices'].copy()
        
        if center:
            # Center at origin
            centroid = vertices.mean(axis=0)
            vertices -= centroid
        
        if scale_to_unit or normalize:
            # Scale to unit bounding box
            bbox_min = vertices.min(axis=0)
            bbox_max = vertices.max(axis=0)
            bbox_size = bbox_max - bbox_min
            max_size = bbox_size.max()
            
            if max_size > 0:
                vertices /= max_size
        
        return {
            'vertices': vertices,
            'faces': mesh['faces']
        }
    
    def create_dataset_index(self, output_file: str = "dataset_index.json"):
        """Create an index of all available datasets"""
        
        index = {
            'timestamp': str(Path(__file__).stat().st_mtime),
            'datasets': self.list_available_datasets()
        }
        
        output_path = self.data_root / output_file
        with open(output_path, 'w') as f:
            json.dump(index, f, indent=2)
        
        logger.info(f"✓ Dataset index saved to {output_path}")
        return index


if __name__ == "__main__":
    # Test the loader
    print("Testing Medical Dataset Loader...")
    
    loader = MedicalDatasetLoader()
    
    # List available datasets
    print("\nAvailable datasets:")
    available = loader.list_available_datasets()
    
    if available:
        for name, info in available.items():
            print(f"\n{name}:")
            print(f"  Path: {info['path']}")
            print(f"  Total meshes: {info['mesh_count']}")
            print(f"  Formats: {info['formats']}")
    else:
        print("  No datasets found")
        print("\nTo add datasets:")
        print("  1. Create data/medical/ directory")
        print("  2. Add meshes in shapenet_medical/, vessel12/, or custom/")
    
    # Create index
    loader.create_dataset_index()
    
    print("\n✓ Dataset loader test complete!")
