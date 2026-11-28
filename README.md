# PolyGen: Generative Text-to-3D Asset Pipeline

**PolyGen** is an end-to-end generative AI pipeline that transforms natural language descriptions into normalized, web-ready 3D `.glb` assets with an interactive Three.js inspection studio.

## System Architecture

```text
[User Prompt]
      │
      ▼
1. PromptEnhancer (app/prompt_enhancer.py)
   ├── Expands short prompts with 3D silhouette, PBR material, and studio lighting descriptors
   └── Supports Gemini 2.5 Flash, OpenAI GPT-4o-mini, and deterministic 3D template fallback
      │
      ▼
2. TextTo3DGenerator (app/generator.py)
   ├── Synthesizes raw 3D geometry via Tripo3D / Hugging Face Inference API
   └── Built-in procedural trimesh synthesis fallback for offline testing
      │
      ▼
3. MeshProcessor (app/mesh_processor.py)
   ├── Repairs normals & filters degenerate/unreferenced vertices (trimesh 4.x)
   ├── Applies quadric polygon decimation (≤15,000 faces)
   └── Centers mesh at origin (0,0,0) and normalizes scale to a unit bounding box
      │
      ▼
4. FastAPI & Three.js Studio (app/main.py, static/)
   └── Interactive WebGL viewport with OrbitControls, wireframe toggle, and .GLB export