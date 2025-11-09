# Examples Directory

Example outputs and reference models.

## Contents

### sports_car_85faces.obj

Example 3D mesh file (OBJ format) for testing and reference.
- Faces: 85
- Format: Wavefront OBJ
- Use: Testing mesh loading, visualization, and export

## Usage

### View Example Mesh

```python
import trimesh

# Load example mesh
mesh = trimesh.load('examples/sports_car_85faces.obj')

# Display info
print(f"Vertices: {len(mesh.vertices)}")
print(f"Faces: {len(mesh.faces)}")

# Show mesh (requires display)
mesh.show()
```

### Compare with Generated Output

```python
from src.core.memory_optimized_pipeline import MemoryOptimizedPipeline
import trimesh

# Generate new mesh
pipeline = MemoryOptimizedPipeline()
result = pipeline.generate_from_text("sports car")
pipeline.export_mesh(result, "outputs/generated_car.obj")

# Load both
example = trimesh.load('examples/sports_car_85faces.obj')
generated = trimesh.load('outputs/generated_car.obj')

# Compare
print(f"Example: {len(example.vertices)} vertices, {len(example.faces)} faces")
print(f"Generated: {len(generated.vertices)} vertices, {len(generated.faces)} faces")
```

## Adding Your Examples

To add your own example files:

```bash
# Copy generated outputs you want to keep as examples
cp outputs/heart.obj examples/heart_example.obj
cp outputs/brain.obj examples/brain_example.obj
```

## File Formats

All examples are in Wavefront OBJ format (.obj):
- Text-based, human-readable
- Widely supported
- Contains vertices, faces, normals
- Can include texture coordinates

## Notes

- Examples are for reference and testing only
- Not required for pipeline operation
- Generated outputs go to `outputs/` directory
