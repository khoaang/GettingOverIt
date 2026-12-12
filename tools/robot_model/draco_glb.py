# Re-encode every mesh in a GLB with Draco (KHR_draco_mesh_compression), about 10x smaller.
# Usage: draco_glb.py IN.glb OUT.glb   (needs DracoPy, numpy)
import json, struct, sys
import numpy as np, DracoPy

CTYPE = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

def read_glb(path):
    data = open(path, 'rb').read()
    magic, _, _ = struct.unpack_from('<III', data, 0)
    assert magic == 0x46546C67, 'not a GLB'
    off, gltf, binc = 12, None, b''
    while off < len(data):
        ln, typ = struct.unpack_from('<II', data, off)
        chunk = data[off+8:off+8+ln]
        if typ == 0x4E4F534A: gltf = json.loads(chunk)
        elif typ == 0x004E4942: binc = chunk
        off += 8 + ln
    return gltf, binc

def accessor(gltf, binc, i):
    a = gltf['accessors'][i]; bv = gltf['bufferViews'][a['bufferView']]
    dt = np.dtype(CTYPE[a['componentType']]); n = NCOMP[a['type']]
    start = bv.get('byteOffset', 0) + a.get('byteOffset', 0)
    arr = np.frombuffer(binc, dt, a['count']*n, start)
    return arr.reshape(-1, n) if n > 1 else arr

def main(src, dst):
    gltf, binc = read_glb(src)
    out = bytearray(); views = []; strip = set()
    def add_view(b):
        while len(out) % 4: out.append(0)
        views.append({'buffer': 0, 'byteOffset': len(out), 'byteLength': len(b)}); out.extend(b)
        return len(views) - 1
    for mesh in gltf['meshes']:
        for prim in mesh['primitives']:
            at = prim['attributes']
            pos = accessor(gltf, binc, at['POSITION']).astype(np.float32)
            idx = accessor(gltf, binc, prim['indices']).astype(np.uint32).reshape(-1, 3)
            nrm = accessor(gltf, binc, at['NORMAL']).astype(np.float32) if 'NORMAL' in at else None
            blob = DracoPy.encode(pos, idx, quantization_bits=14, compression_level=7, normals=nrm,
                                  normal_quantization_bits=10)
            ids = {'POSITION': 0}
            if nrm is not None: ids['NORMAL'] = 1
            prim['attributes'] = {k: at[k] for k in ids}
            prim['extensions'] = {'KHR_draco_mesh_compression': {'bufferView': add_view(blob), 'attributes': ids}}
            strip.update([at[k] for k in ids] + [prim['indices']])
    for i in strip:          # accessors stay (counts, bounds) without data; some are shared, so do this last
        gltf['accessors'][i].pop('bufferView', None); gltf['accessors'][i].pop('byteOffset', None)
    used = {a for m in gltf['meshes'] for p in m['primitives'] for a in list(p['attributes'].values()) + [p['indices']]}
    # Drop accessors nothing uses any more and renumber the rest.
    keep = sorted(used); remap = {old: new for new, old in enumerate(keep)}
    gltf['accessors'] = [gltf['accessors'][i] for i in keep]
    for m in gltf['meshes']:
        for p in m['primitives']:
            p['attributes'] = {k: remap[v] for k, v in p['attributes'].items()}; p['indices'] = remap[p['indices']]
    gltf['bufferViews'] = views
    gltf['buffers'] = [{'byteLength': len(out)}]
    for k in ('extensionsUsed', 'extensionsRequired'):
        gltf[k] = sorted(set(gltf.get(k, [])) | {'KHR_draco_mesh_compression'})
    js = json.dumps(gltf, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4); out += b'\0' * (-len(out) % 4)
    total = 12 + 8 + len(js) + 8 + len(out)
    with open(dst, 'wb') as f:
        f.write(struct.pack('<III', 0x46546C67, 2, total))
        f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack('<II', len(out), 0x004E4942)); f.write(out)
    print(f'{src}: {len(binc)/1e6:.1f} MB of mesh data -> {dst}: {total/1e6:.1f} MB')

if __name__ == '__main__':
    main(*sys.argv[1:3])
