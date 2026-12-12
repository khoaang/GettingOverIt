# Assemble rail + carriage + LeArm into one GLB (meters, glTF Y-up) for the report page.
# Usage: build_glb.py ARM_PKL CAD_DIR OUT.glb
#   ARM_PKL  from extract_arm.py (Hiwonder's "Robotic Arm Schematics.3dm")
#   CAD_DIR  the rail parts as STL (Hori_Conn, Endstop, Base_Plate, Bot_Spacer, Ultrasonic Mount)
# Desk frame while building: x forward (over the desk), y along the rail (arm's left), z up, mm.
import pickle, numpy as np, trimesh, fast_simplification as fs
from trimesh.visual.material import PBRMaterial
from trimesh.visual import TextureVisuals
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_links as L
ARM_PKL, CAD_DIR, OUT = sys.argv[1:4]

def mat(rgb, metal=0.0, rough=0.6):
    return PBRMaterial(baseColorFactor=[c/255 for c in rgb]+[1.0], metallicFactor=metal, roughnessFactor=rough)
def paint(m, rgb, **k):
    m.visual = TextureVisuals(material=mat(rgb, **k)); return m
def place(m, R=np.eye(3), t=(0,0,0)):
    T=np.eye(4); T[:3,:3]=R; T[:3,3]=t; m=m.copy(); m.apply_transform(T); return m
def stl(name, faces=2500):
    m=trimesh.load(f'{CAD_DIR}/{name}.STL'); m.apply_translation(-m.bounds[0])
    if len(m.faces) > faces:   # printed parts: flat faces, they simplify well
        v,f = fs.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32), target_reduction=1-faces/len(m.faces))
        m = trimesh.Trimesh(v, f)
    return m
def boxed(m):  # centre in x,y; bottom at z=0
    lo,hi=m.bounds; m.apply_translation([-(lo[0]+hi[0])/2, -(lo[1]+hi[1])/2, -lo[2]]); return m

PRINT=[22,22,26]; ALU=[30,30,34]
RAIL_L, RAIL_W, EXT = 790.0, 140.0, 20.0
CB_T = 7.5                       # crossbar thickness; it is bolted under the rails
Z_RAIL = 13.5                    # the rails stand on the supports (Bot_Spacer, 13.5 thick lying down)
rail_parts, carriage_parts = [], []

# Two 2020 extrusions with a slot groove on each face (a plain profile reads fine at this scale).
def extrusion(length):
    core = trimesh.creation.box([EXT, length, EXT])
    return core
for x in (-(RAIL_W-EXT)/2, (RAIL_W-EXT)/2):
    e = extrusion(RAIL_L); e.apply_translation([x, 0, Z_RAIL+EXT/2])
    rail_parts.append(('extrusion', paint(e, ALU, metal=0.5, rough=0.45)))
    for side in (-1, 1):   # dark slot lines on the top and outer faces
        s = trimesh.creation.box([6, RAIL_L, 0.6]); s.apply_translation([x, 0, Z_RAIL+EXT+0.1])
        rail_parts.append(('slot', paint(s, [8,8,8])))
        s = trimesh.creation.box([0.6, RAIL_L, 6]); s.apply_translation([x+side*(EXT/2+0.1), 0, Z_RAIL+EXT/2])
        rail_parts.append(('slot', paint(s, [8,8,8])))

# Crossbars (Hori_Conn): native 80 along x, 140 along y. Rotate so 140 runs across the rail (x).
Rz90 = np.array([[0,-1,0],[1,0,0],[0,0,1]], float)
cb = boxed(place(stl('Hori_Conn'), Rz90))
rail_parts.append(('crossbar', paint(place(cb, t=(0,-29.0,Z_RAIL-CB_T)), PRINT)))   # desk y 0.441; the rail's middle is 0.47

# Rail supports (Bot_Spacer) at the 1/4 and 3/4 marks, under both rails. Lying down: native
# x (50.8) runs along the rail, y (13.5) is the height, z (40) points out from under the rail.
Rcyc0 = np.array([[0,0,1],[1,0,0],[0,1,0]], float)
sp = place(stl('Bot_Spacer'), Rcyc0)
sp.apply_translation([-sp.bounds[0][0], -(sp.bounds[0][1]+sp.bounds[1][1])/2, -sp.bounds[0][2]])
Rz180 = np.diag([-1.0,-1.0,1.0])
for y in (-RAIL_L/4, RAIL_L/4):
    for sgn in (-1, 1):
        m = place(sp, t=((RAIL_W/2-EXT), 0, 0))       # starts at the rail's inner edge, sticks out
        if sgn < 0: m = place(m, Rz180)
        rail_parts.append(('support', paint(place(m, t=(0,y,0)), PRINT)))

# End plates (Endstop): native 140 x 100 x 3, tabs at y=0 (bottom). Stand them up: y -> z.
Rx90 = np.array([[1,0,0],[0,0,-1],[0,1,0]], float)
es = boxed(place(stl('Endstop'), Rx90))
for sgn in (-1, 1):
    m = place(es, t=(0, sgn*(RAIL_L/2+1.5), 0))
    rail_parts.append(('endplate', paint(m, PRINT)))

# Carriage plate (Base_Plate): native x 127.6 (along rail), y 9 (thickness), z 170 (across).
Rcyc = np.array([[0,0,1],[1,0,0],[0,1,0]], float)   # new x=old z, new y=old x, new z=old y
plate = boxed(place(stl('Base_Plate'), Rcyc))
Z_PLATE = Z_RAIL + EXT + 3.0
carriage_parts.append(('plate', paint(place(plate, t=(0,0,Z_PLATE)), PRINT)))
PLATE_TOP = Z_PLATE + plate.extents[2]
# V-wheels hugging the outside of each extrusion, axles down from the plate.
for x in (-(RAIL_W/2+6), RAIL_W/2+6):
    for y in (-42, 42):
        w = trimesh.creation.cylinder(radius=12, height=10, sections=32); w.apply_translation([x, y, Z_RAIL+EXT/2])
        carriage_parts.append(('wheel', paint(w, [12,12,14], rough=0.8)))
        a = trimesh.creation.cylinder(radius=2.5, height=Z_PLATE-(Z_RAIL+EXT/2)+2, sections=16)
        a.apply_translation([x, y, (Z_PLATE+Z_RAIL+EXT/2)/2]); carriage_parts.append(('axle', paint(a,[170,170,175],metal=1,rough=0.3)))
# Ultrasonic sensor on the carriage, facing +y (the s_max end), in its printed mount.
um = boxed(place(stl('Ultrasonic Mount'), np.array([[1,0,0],[0,0,1],[0,-1,0]], float)))
YS = plate.extents[1]/2 - 4
carriage_parts.append(('sonar_mount', paint(place(um, t=(-30, YS, PLATE_TOP)), PRINT)))
pcb = trimesh.creation.box([45, 1.6, 20]); pcb.apply_translation([-30, YS+7, PLATE_TOP+um.extents[2]+10])
carriage_parts.append(('sonar_pcb', paint(pcb, [20,70,160])))
for dx in (-13, 13):
    c = trimesh.creation.cylinder(radius=8, height=12, sections=32)
    c.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[1,0,0]))
    c.apply_translation([-30+dx, YS+7+6.8, PLATE_TOP+um.extents[2]+10])
    carriage_parts.append(('sonar_can', paint(c, [200,200,205], metal=1, rough=0.35)))

# LeArm: copy B of the Hiwonder model, without its kit base board, the controller on it, and its feet.
objs = pickle.load(open(ARM_PKL,'rb'))
TEAL=[30,140,170]; BLK=[22,22,25]
COL={'白色':([235,235,235],0,.5),'螺丝':([180,180,186],1,.35),'钣金':(TEAL,.6,.35),'银色':(TEAL,.6,.35),
     '黑色反光':([10,10,12],0,.2),'铜色':([175,175,180],1,.3),'黑色':(BLK,0,.6),'黑色螺丝':([35,35,38],1,.4),
     '蓝色':(TEAL,.6,.35),'黑色钣金':(BLK,.3,.5),'黄色':([230,190,40],0,.5),'绿色':([30,120,60],0,.5),
     '金色':([212,175,55],1,.3),'镜头':([5,5,5],0,.1),'屏幕':([40,70,110],0,.15),'橙色':([230,120,30],0,.5)}
# Fraction of triangles kept per part. Rhino's render meshes are far denser than a web page needs,
# but cutting too hard leaves jagged edges on round parts; the page gets Draco compression instead.
KEEP={'螺丝':0.08,'黑色螺丝':0.08,'银色':0.12,'铜色':0.12}   # screws, pins: tiny at this size
KEEP_DEFAULT, KEEP_MIN = 0.3, 300
arm=[]
for o in objs:
    lo,hi=o['v'].min(0),o['v'].max(0); c=(lo+hi)/2
    if c[0] < 130: continue                      # the other copy
    if lo[1] > 130: continue                     # controller board and parts on the kit base
    if (hi-lo).max() > 200 and hi[2] < 10: continue  # kit base board
    if hi[2] < 6: continue                       # feet under the kit base
    if hi[2] < 10 and o['layer'] == '螺丝': continue  # screws that held the kit base board
    arm.append(o)
PIV = np.array([256.5, 55.0])                    # turntable axis in model coordinates
z0 = min(o['v'][:,2].min() for o in arm)
# What turns with the base servo: everything above the top plate of the fixed stack, plus the
# servo horn screws just under it (the long screws through the plates stay with the stack).
def turns(lo, hi):
    return lo[2] >= 77.6 or (lo[2] >= 74.5 and (hi-lo)[:2].max() < 60)
Rarm = np.array([[0,-1,0],[1,0,0],[0,0,1]], float)  # model -y (gripper side) -> desk +x
def to_arm(v):
    v=np.asarray(v,dtype=np.float64).copy(); v[...,0]-=PIV[0]; v[...,1]-=PIV[1]; v[...,2]-=z0
    return v@Rarm.T

# Moving parts, each a node at its joint (arm frame, mm). Pitch joints turn about y, the wrist roll
# about x, the gripper gears and idlers about z; the fingers only translate.
X = L.ROLL_X
PIVOTS = {
    'yaw': np.array([0.0, 0.0, 0.0]),
    'shoulder': to_arm([X, *L.SH]), 'elbow': to_arm([X, *L.EL]), 'wrist': to_arm([X, *L.WR]),
    'roll': to_arm([X, *L.ROLL]),
    'gear_L': to_arm([*L.GEAR, 232.0]), 'gear_R': to_arm([2*L.XC-L.GEAR[0], L.GEAR[1], 232.0]),
    'idler_L': to_arm([*L.IDLER, 232.0]), 'idler_R': to_arm([2*L.XC-L.IDLER[0], L.IDLER[1], 232.0]),
    'finger_L': to_arm([*L.FINGER, 232.0]), 'finger_R': to_arm([2*L.XC-L.FINGER[0], L.FINGER[1], 232.0]),
}
PARENT = {'yaw': 'arm', 'shoulder': 'yaw', 'elbow': 'shoulder', 'wrist': 'elbow', 'roll': 'wrist',
          'gear_L': 'roll', 'gear_R': 'roll', 'idler_L': 'roll', 'idler_R': 'roll', 'finger_L': 'roll', 'finger_R': 'roll'}
LINK_NODE = {1: 'yaw', 2: 'shoulder', 3: 'elbow', 4: 'wrist', 5: 'roll'}
def node_of(o):
    lo, hi = o['v'].min(0), o['v'].max(0)
    if not turns(lo, hi): return 'arm'
    n = LINK_NODE[L.link_of(o, lo, hi)]
    if n == 'roll':
        g = L.grip_part(o, lo, hi)
        if g != 'body': n = f'{g[0]}_{g[1]}'
    return n
groups={}
for o in arm:
    groups.setdefault((node_of(o), o['layer']), []).append(o)
parts={}          # node -> [(name, mesh in the node's frame)]
for (node,layer),os_ in groups.items():
    vs=[];fa=[];off=0
    keep=KEEP.get(layer, KEEP_DEFAULT)
    for o in os_:   # simplify each part on its own: merged plates tear when simplified together
        m=trimesh.Trimesh(to_arm(o['v']),o['f'],process=True)
        n=len(m.faces)
        floor = KEEP_MIN if layer not in KEEP else 24
        if n > floor:
            v2,f2=fs.simplify(m.vertices.astype(np.float32),m.faces.astype(np.int32),
                              target_reduction=1-max(floor/n, keep))
            m=trimesh.Trimesh(v2,f2)
        vs.append(m.vertices); fa.append(m.faces+off); off+=len(m.vertices)
    m=trimesh.Trimesh(np.concatenate(vs)-(PIVOTS[node] if node!='arm' else 0),np.concatenate(fa))
    rgb,met,ro=COL.get(layer,([150,150,150],0,.6)); paint(m,rgb,metal=met,rough=ro)
    parts.setdefault(node,[]).append((layer,m))

# Googly eyes on the K210 housing (front face at model y = 5.46, facing model -y). The camera
# rides on the wrist link.
FRONT_Y = 5.46; EYE_R = 7.8; PUPIL_R = 4.6
eyes=[]
for side,dx in (('L',-14.0),('R',14.0)):
    c = to_arm([254.0+dx, FRONT_Y, 282.0]) - PIVOTS['wrist']
    w = trimesh.creation.cylinder(radius=EYE_R, height=1.4, sections=48)
    w.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    w.apply_translation(c+[0.7,0,0]); parts['wrist'].append(('eye_'+side, paint(w,[250,250,250],rough=0.25)))
    d = trimesh.creation.icosphere(subdivisions=3, radius=EYE_R); d.apply_scale([0.35,1,1])
    d.apply_translation(c+[1.4,0,0])   # back half sits inside the housing
    eyes.append(('dome_'+side, d, None))
    p = trimesh.creation.cylinder(radius=PUPIL_R, height=1.0, sections=40)
    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2,[0,1,0]))
    eyes.append(('pupil_'+side, paint(p,[8,8,8],rough=0.3), c+[1.4+0.5,0,0]))

# Scene graph: root (Z-up mm -> Y-up m) / rail, carriage / arm / yaw / shoulder / ... The page
# reads link lengths and rest angles from these node positions, and the fingertip from 'tip'.
s = trimesh.Scene()
root = np.eye(4); root[:3,:3] = np.array([[0,1,0],[0,0,1],[1,0,0]],float)*0.001
s.graph.update(frame_to='robot', frame_from=s.graph.base_frame, matrix=root)
def add(items, parent, prefix):
    for i,(n,m) in enumerate(items): s.add_geometry(m, node_name=f'{prefix}_{n}_{i}', geom_name=f'{prefix}_{n}_{i}', parent_node_name=parent)
def tr(v): T=np.eye(4); T[:3,3]=v; return T
s.graph.update(frame_to='rail', frame_from='robot', matrix=np.eye(4))
s.graph.update(frame_to='carriage', frame_from='robot', matrix=np.eye(4))
s.graph.update(frame_to='arm', frame_from='carriage', matrix=tr([0,0,PLATE_TOP]))
for n in PIVOTS:   # parents come first in the dict
    par = PARENT[n]; s.graph.update(frame_to=n, frame_from=par, matrix=tr(PIVOTS[n]-(PIVOTS[par] if par!='arm' else 0)))
s.graph.update(frame_to='tip', frame_from='roll', matrix=tr(to_arm([L.XC, -114.0, 231.0])-PIVOTS['roll']))
add(rail_parts,'rail','rail'); add(carriage_parts,'carriage','car')
for node, items in parts.items(): add(items, node, node)
for n,m,c in eyes:
    if c is None:   # clear dome
        m.visual = TextureVisuals(material=PBRMaterial(baseColorFactor=[1,1,1,0.18], metallicFactor=0, roughnessFactor=0.05, alphaMode='BLEND'))
        s.add_geometry(m, node_name=n, geom_name=n, parent_node_name='wrist')
    else:           # pupils get their own node at the eye centre, so the page can wobble them
        s.graph.update(frame_to=n, frame_from='wrist', matrix=tr(c))
        s.add_geometry(m, node_name=n+'_mesh', geom_name=n, parent_node_name=n)
s.export(OUT)
tris=sum(len(g.faces) for g in s.geometry.values())
print("tris", tris, "plate_top", PLATE_TOP, {k: v.round(1).tolist() for k, v in PIVOTS.items() if k in ('shoulder','elbow','wrist','roll')})
