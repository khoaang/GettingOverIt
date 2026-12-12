# Pull the render meshes out of Hiwonder's LeArm .3dm, one per object, with their layer names.
# Usage: extract_arm.py ARM.3dm OUT.pkl   (needs rhino3dm, numpy)
import sys, rhino3dm, numpy as np, trimesh, pickle
f = rhino3dm.File3dm.Read(sys.argv[1])
layers = {l.Index: l.FullPath for l in f.Layers}
out = []
def conv(m):
    m.Faces.ConvertQuadsToTriangles()
    v = np.array([[p.X,p.Y,p.Z] for p in m.Vertices], dtype=np.float32)
    F=[m.Faces[i] for i in range(len(m.Faces))]; fa = np.array([[q.A,q.B,q.C] for q in F], dtype=np.int64)
    return v, fa
for i,o in enumerate(f.Objects):
    g=o.Geometry; parts=[]
    if isinstance(g,rhino3dm.Brep):
        parts=[g.Faces[k].GetMesh(rhino3dm.MeshType.Any) for k in range(len(g.Faces))]
    elif isinstance(g,rhino3dm.Extrusion):
        parts=[g.GetMesh(rhino3dm.MeshType.Any)]
    vs=[];fs=[];off=0
    for m in parts:
        if m is None: continue
        v,fa=conv(m); vs.append(v); fs.append(fa+off); off+=len(v)
    if not vs: continue
    out.append(dict(i=i, layer=layers[o.Attributes.LayerIndex], name=o.Attributes.Name,
                    v=np.concatenate(vs), f=np.concatenate(fs)))
pickle.dump(out, open(sys.argv[2],'wb'))
V=np.concatenate([o['v'] for o in out]); print(len(out), "objs", sum(len(o['f']) for o in out), "tris", V.min(0), V.max(0))
