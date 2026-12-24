# Leather jacket character

| File | Use |
|---|---|
| `character.glb` | Full-quality rigged model for Blender, Unity, Unreal, Spline |
| `character.web.glb` | Compressed copy (meshopt + WebP) loaded by the viewer |
| `index.html` | Interactive viewer; serve the folder over HTTP (`python3 -m http.server`) |
| `build.py`, `sculpt.py` | Source: sculpts, rigs, animates and exports the model |

Clips: `Idle`, `Wave`, `Walk` (in place). The skeleton has 17 bones; the face has no expression rig.

Rebuild (Python 3.13):

```bash
pip install bpy numpy scipy scikit-image pillow && python3 build.py
```

```bash
npx @gltf-transform/cli optimize character.glb character.web.glb --compress meshopt --simplify true --simplify-ratio 0.5 --simplify-error 0.0004 --texture-compress webp --flatten false --join false --palette false --instance false
```
