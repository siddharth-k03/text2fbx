"""
FBX Exporter for Text2FBX Pipeline
Handles export of 3D meshes to FBX and other formats
"""

import trimesh
import numpy as np
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path
import struct
import base64

logger = logging.getLogger(__name__)


class FBXExporter:
    """Export meshes to FBX and other 3D formats"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize FBX exporter
        
        Args:
            config: Export configuration
        """
        self.config = config if config else {
            "ascii_format": False,
            "embed_textures": True,
            "animation_support": False
        }
        
        logger.info("FBX exporter initialized")
        
    def export(
        self,
        mesh_data: Dict[str, Any],
        output_path: Union[str, Path],
        embed_textures: bool = True,
        format: str = "fbx"
    ) -> str:
        """
        Export mesh to FBX or other format
        
        Args:
            mesh_data: Dictionary with mesh data (vertices, faces, etc.)
            output_path: Output file path (without extension)
            embed_textures: Whether to embed textures
            format: Export format (fbx, obj, gltf, usd)
            
        Returns:
            Path to exported file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create trimesh object
        mesh = self._create_trimesh(mesh_data)
        
        # Export based on format
        if format.lower() == "fbx":
            file_path = self._export_fbx(mesh, output_path, embed_textures)
        elif format.lower() == "obj":
            file_path = self._export_obj(mesh, output_path)
        elif format.lower() == "gltf" or format.lower() == "glb":
            file_path = self._export_gltf(mesh, output_path, binary=(format.lower() == "glb"))
        elif format.lower() == "usd":
            file_path = self._export_usd(mesh, output_path)
        else:
            # Default to PLY
            file_path = self._export_ply(mesh, output_path)
            
        logger.info(f"Exported mesh to {file_path}")
        return str(file_path)
        
    def _create_trimesh(self, mesh_data: Dict[str, Any]) -> trimesh.Trimesh:
        """
        Create trimesh object from mesh data
        
        Args:
            mesh_data: Dictionary with mesh data
            
        Returns:
            Trimesh object
        """
        import torch
        
        # Extract data
        vertices = mesh_data["vertices"]
        faces = mesh_data["faces"]
        
        # Convert from torch if needed
        if isinstance(vertices, torch.Tensor):
            vertices = vertices.cpu().numpy()
        if isinstance(faces, torch.Tensor):
            faces = faces.cpu().numpy()
            
        # Create base mesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        
        # Add normals if available
        if "normals" in mesh_data:
            normals = mesh_data["normals"]
            if isinstance(normals, torch.Tensor):
                normals = normals.cpu().numpy()
            mesh.vertex_normals = normals
            
        # Add UV coordinates if available
        if "uv_coords" in mesh_data:
            uv_coords = mesh_data["uv_coords"]
            if isinstance(uv_coords, torch.Tensor):
                uv_coords = uv_coords.cpu().numpy()
            mesh.visual = trimesh.visual.TextureVisuals(uv=uv_coords)
            
        return mesh
        
    def _export_fbx(
        self,
        mesh: trimesh.Trimesh,
        output_path: Path,
        embed_textures: bool
    ) -> str:
        """
        Export mesh to FBX format
        
        Since trimesh doesn't natively support FBX, we'll create a basic ASCII FBX
        or use a conversion approach
        
        Args:
            mesh: Trimesh object
            output_path: Output path
            embed_textures: Whether to embed textures
            
        Returns:
            Path to FBX file
        """
        fbx_path = output_path.with_suffix(".fbx")
        
        try:
            # Try using pymeshlab if available
            import pymeshlab
            
            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(
                vertex_matrix=mesh.vertices,
                face_matrix=mesh.faces
            ))
            ms.save_current_mesh(str(fbx_path))
            
        except ImportError:
            # Fallback: Create basic ASCII FBX
            logger.warning("PyMeshLab not available. Creating basic ASCII FBX.")
            self._write_ascii_fbx(mesh, fbx_path, embed_textures)
            
        return str(fbx_path)
        
    def _write_ascii_fbx(
        self,
        mesh: trimesh.Trimesh,
        fbx_path: Path,
        embed_textures: bool
    ):
        """
        Write basic ASCII FBX file
        
        Args:
            mesh: Trimesh object
            fbx_path: Output path
            embed_textures: Whether to embed textures
        """
        with open(fbx_path, 'w') as f:
            # FBX header
            f.write("; FBX 7.5.0 project file\n")
            f.write("; Created by Text2FBX Pipeline\n")
            f.write("\n")
            
            # FBX version
            f.write("FBXHeaderExtension: {\n")
            f.write("    FBXHeaderVersion: 1003\n")
            f.write("    FBXVersion: 7500\n")
            f.write("}\n\n")
            
            # Global settings
            f.write("GlobalSettings: {\n")
            f.write("    Properties70: {\n")
            f.write('        P: "UpAxis", "int", "Integer", "",1\n')
            f.write('        P: "UpAxisSign", "int", "Integer", "",1\n')
            f.write('        P: "FrontAxis", "int", "Integer", "",2\n')
            f.write('        P: "FrontAxisSign", "int", "Integer", "",1\n')
            f.write('        P: "CoordAxis", "int", "Integer", "",0\n')
            f.write('        P: "CoordAxisSign", "int", "Integer", "",1\n')
            f.write("    }\n")
            f.write("}\n\n")
            
            # Objects
            f.write("Objects: {\n")
            
            # Geometry
            f.write("    Geometry: 1, \"Geometry::\", \"Mesh\" {\n")
            
            # Vertices
            f.write(f"        Vertices: *{len(mesh.vertices) * 3} {{\n")
            f.write("            a: ")
            for i, v in enumerate(mesh.vertices):
                if i > 0:
                    f.write(",")
                f.write(f"{v[0]},{v[1]},{v[2]}")
            f.write("\n        }\n")
            
            # Faces
            f.write(f"        PolygonVertexIndex: *{len(mesh.faces) * 3} {{\n")
            f.write("            a: ")
            for i, face in enumerate(mesh.faces):
                if i > 0:
                    f.write(",")
                # Last vertex of each face is negative (FBX convention)
                f.write(f"{face[0]},{face[1]},{-face[2]-1}")
            f.write("\n        }\n")
            
            # Normals
            if hasattr(mesh, 'vertex_normals'):
                f.write(f"        Normals: *{len(mesh.vertex_normals) * 3} {{\n")
                f.write("            a: ")
                for i, n in enumerate(mesh.vertex_normals):
                    if i > 0:
                        f.write(",")
                    f.write(f"{n[0]},{n[1]},{n[2]}")
                f.write("\n        }\n")
                
            f.write("    }\n")  # End Geometry
            
            # Model
            f.write("    Model: 2, \"Model::Mesh\", \"Mesh\" {\n")
            f.write("        Properties70: {\n")
            f.write('            P: "RotationActive", "bool", "", "",1\n')
            f.write('            P: "InheritType", "enum", "", "",1\n')
            f.write('            P: "ScalingMax", "Vector3D", "Vector", "",0,0,0\n')
            f.write("        }\n")
            f.write("    }\n")
            
            f.write("}\n\n")  # End Objects
            
            # Connections
            f.write("Connections: {\n")
            f.write("    C: \"OO\",1,2\n")  # Connect Geometry to Model
            f.write("}\n")
            
    def _export_obj(self, mesh: trimesh.Trimesh, output_path: Path) -> str:
        """
        Export mesh to OBJ format
        
        Args:
            mesh: Trimesh object
            output_path: Output path
            
        Returns:
            Path to OBJ file
        """
        obj_path = output_path.with_suffix(".obj")
        mesh.export(str(obj_path), file_type='obj')
        return str(obj_path)
        
    def _export_gltf(
        self,
        mesh: trimesh.Trimesh,
        output_path: Path,
        binary: bool = True
    ) -> str:
        """
        Export mesh to glTF/GLB format
        
        Args:
            mesh: Trimesh object
            output_path: Output path
            binary: Whether to export as binary GLB
            
        Returns:
            Path to glTF/GLB file
        """
        extension = ".glb" if binary else ".gltf"
        gltf_path = output_path.with_suffix(extension)
        
        # Export with trimesh
        mesh.export(str(gltf_path))
        
        return str(gltf_path)
        
    def _export_usd(self, mesh: trimesh.Trimesh, output_path: Path) -> str:
        """
        Export mesh to USD format
        
        Args:
            mesh: Trimesh object
            output_path: Output path
            
        Returns:
            Path to USD file
        """
        usd_path = output_path.with_suffix(".usd")
        
        try:
            # Try using USD Python bindings if available
            from pxr import Usd, UsdGeom, Vt, Gf
            
            # Create USD stage
            stage = Usd.Stage.CreateNew(str(usd_path))
            
            # Create mesh
            mesh_prim = UsdGeom.Mesh.Define(stage, '/mesh')
            
            # Set vertices
            mesh_prim.CreatePointsAttr(Vt.Vec3fArray(mesh.vertices.tolist()))
            
            # Set faces
            face_counts = [3] * len(mesh.faces)  # All triangles
            mesh_prim.CreateFaceVertexCountsAttr(face_counts)
            mesh_prim.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist())
            
            # Set normals if available
            if hasattr(mesh, 'vertex_normals'):
                mesh_prim.CreateNormalsAttr(Vt.Vec3fArray(mesh.vertex_normals.tolist()))
                
            # Save
            stage.GetRootLayer().Save()
            
        except ImportError:
            logger.warning("USD Python bindings not available. Exporting as PLY instead.")
            return self._export_ply(mesh, output_path)
            
        return str(usd_path)
        
    def _export_ply(self, mesh: trimesh.Trimesh, output_path: Path) -> str:
        """
        Export mesh to PLY format
        
        Args:
            mesh: Trimesh object
            output_path: Output path
            
        Returns:
            Path to PLY file
        """
        ply_path = output_path.with_suffix(".ply")
        mesh.export(str(ply_path), file_type='ply')
        return str(ply_path)
        
    def export_with_texture(
        self,
        mesh_data: Dict[str, Any],
        texture_data: np.ndarray,
        output_path: Union[str, Path]
    ) -> str:
        """
        Export mesh with texture
        
        Args:
            mesh_data: Mesh data dictionary
            texture_data: Texture as numpy array
            output_path: Output path
            
        Returns:
            Path to exported file
        """
        output_path = Path(output_path)
        
        # Create mesh
        mesh = self._create_trimesh(mesh_data)
        
        # Create texture
        from PIL import Image
        texture_image = Image.fromarray((texture_data * 255).astype(np.uint8))
        
        # Save texture
        texture_path = output_path.with_suffix(".png")
        texture_image.save(texture_path)
        
        # Add texture to mesh
        if hasattr(mesh, 'visual') and hasattr(mesh.visual, 'material'):
            mesh.visual.material.image = texture_image
            
        # Export with material
        return self.export(mesh_data, output_path)
        
    def create_preview_image(
        self,
        mesh: trimesh.Trimesh,
        output_path: Union[str, Path],
        resolution: tuple = (512, 512)
    ) -> str:
        """
        Create preview image of mesh
        
        Args:
            mesh: Trimesh object
            output_path: Output path for image
            resolution: Image resolution
            
        Returns:
            Path to preview image
        """
        output_path = Path(output_path).with_suffix(".png")
        
        # Create scene
        scene = mesh.scene()
        
        # Render
        try:
            # Get PNG of scene
            png = scene.save_image(resolution=resolution)
            
            # Save
            with open(output_path, 'wb') as f:
                f.write(png)
                
        except Exception as e:
            logger.error(f"Failed to create preview: {e}")
            
        return str(output_path)