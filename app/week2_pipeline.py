import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import trimesh


def repair_and_align_mesh(
    mesh_path: str | Path,
    target_faces: int = 5000,
) -> tuple[trimesh.Trimesh, Dict[str, Any]]:
    """Repair topology, align to ground plane (Y=0), normalize scale, and decimate."""
    loaded = trimesh.load(str(mesh_path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError(f"No valid mesh geometry found in {mesh_path}")
        mesh = trimesh.util.concatenate(meshes)
    else:
        mesh = loaded

    # 1. Strip degenerate/duplicate faces (trimesh 4.x compatible)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()

    # 2. Repair normals, winding, and holes
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fill_holes(mesh)

    # 3. Normalize scale to unit bounding box and sit flush on Y=0 ground plane
    bounds = mesh.bounds
    extents = bounds[1] - bounds[0]
    max_extent = float(np.max(extents))
    if max_extent > 0:
        mesh.apply_scale(1.0 / max_extent)

    bounds = mesh.bounds
    center_x = (bounds[0][0] + bounds[1][0]) / 2.0
    min_y = bounds[0][1]
    center_z = (bounds[0][2] + bounds[1][2]) / 2.0
    mesh.apply_translation([-center_x, -min_y, -center_z])

    # 4. Decimate if polygon count exceeds target_faces
    initial_faces = len(mesh.faces)
    if target_faces and initial_faces > target_faces:
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        except Exception:
            pass  # Fallback safely if fast-simplification backend is unavailable

    final_bounds = mesh.bounds
    stats = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "initial_faces": int(initial_faces),
        "is_watertight": bool(mesh.is_watertight),
        "bounding_box_min": [round(float(v), 4) for v in final_bounds[0]],
        "bounding_box_max": [round(float(v), 4) for v in final_bounds[1]],
    }
    return mesh, stats


def export_multi_format(
    mesh: trimesh.Trimesh,
    base_output_path: Path,
    formats: List[str],
    metadata: Dict[str, Any],
) -> List[Path]:
    """Export cleaned mesh to requested formats alongside a JSON metadata sidecar."""
    base_output_path.parent.mkdir(parents=True, exist_ok=True)
    exported_files: List[Path] = []

    for fmt in formats:
        clean_fmt = fmt.strip().lower().lstrip(".")
        out_file = base_output_path.with_suffix(f".{clean_fmt}")
        mesh.export(str(out_file), file_type=clean_fmt)
        exported_files.append(out_file)

    meta_file = base_output_path.with_name(f"{base_output_path.name}_meta.json")
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    exported_files.append(meta_file)
    return exported_files


def get_cached_raw_mesh(prompt: str, cache_dir: Path) -> Path | None:
    """Return cached raw mesh path for an identical prompt hash if it exists."""
    prompt_hash = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
    cached_glb = cache_dir / f"raw_{prompt_hash}.glb"
    return cached_glb if cached_glb.exists() else None


def save_raw_mesh_to_cache(prompt: str, raw_mesh_path: Path, cache_dir: Path) -> Path:
    """Store a generated raw mesh in the local prompt-hash cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_hash = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]
    cached_glb = cache_dir / f"raw_{prompt_hash}{raw_mesh_path.suffix}"
    if raw_mesh_path.resolve() != cached_glb.resolve():
        shutil.copy2(raw_mesh_path, cached_glb)
    return cached_glb