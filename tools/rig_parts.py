"""Rig a part-grouped character GLB (body/head/leftArm/rightArm/leftLeg/rightLeg/cape groups, no skeleton)
with the game's 16-bone armature, so it poses like every other character.

Every mesh is baked into model space, scaled to game size, bound rigidly to one bone, and merged per material
(one skinned primitive per material, so the model is a handful of draw calls).

usage: python3 rig_parts.py in.glb out.glb [scale]
"""
import json, struct, sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
S = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 0.47

data = open(src, 'rb').read()
jl = struct.unpack('<I', data[12:16])[0]
gl = json.loads(data[20:20 + jl])
bo = 20 + jl; bl = struct.unpack('<I', data[bo:bo + 4])[0]
BIN = data[bo + 8:bo + 8 + bl]

def mat(n):
    if 'matrix' in n: return np.array(n['matrix'], float).reshape(4, 4).T
    T = np.eye(4); R = np.eye(4); Sc = np.eye(4)
    if 'translation' in n: T[:3, 3] = n['translation']
    if 'rotation' in n:
        x, y, z, w = n['rotation']
        R[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    if 'scale' in n: Sc[0, 0], Sc[1, 1], Sc[2, 2] = n['scale']
    return T @ R @ Sc

CT = {5126: ('<f4', 4), 5125: ('<u4', 4), 5123: ('<u2', 2), 5121: ('<u1', 1)}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
def acc(i):
    a = gl['accessors'][i]; bv = gl['bufferViews'][a['bufferView']]
    dt, sz = CT[a['componentType']]; nc = NC[a['type']]
    o = bv.get('byteOffset', 0) + a.get('byteOffset', 0); stride = bv.get('byteStride', 0)
    if stride and stride != sz * nc:
        raw = np.frombuffer(BIN, dtype=np.uint8, count=stride * a['count'], offset=o).reshape(a['count'], stride)[:, :sz * nc]
        arr = np.frombuffer(raw.tobytes(), dtype=dt).reshape(a['count'], nc)
    else:
        arr = np.frombuffer(BIN, dtype=dt, count=a['count'] * nc, offset=o).reshape(a['count'], nc)
    arr = arr.astype(np.float64 if dt == '<f4' else np.int64)
    if a.get('normalized') and dt != '<f4': arr = arr / {1: 255, 2: 65535}[sz]
    return arr

# collect every mesh with its world matrix and the top group it sits under (the groups are children of 'body')
parts = []
def walk(i, M, group, held=False):
    n = gl['nodes'][i]; M2 = M @ mat(n); name = n.get('name', '')
    held = held or any(k in name.lower() for k in ('weapon', 'staff', 'sword', 'blade', 'spear'))
    if 'mesh' in n: parts.append((('weapon ' if held else '') + name, group, M2, n['mesh']))
    for c in n.get('children', []):
        cn = gl['nodes'][c].get('name')
        walk(c, M2, cn if group is None and (gl['nodes'][i].get('name', '').lower() == 'body' or (cn or '').lower() == 'head') else group, held)
for r in gl['scenes'][gl.get('scene', 0)]['nodes']: walk(r, np.eye(4), None)

# group pivots (in source units) come from the group nodes' own positions under 'body'
body_i = next((k for k, n in enumerate(gl['nodes']) if n.get('name', '').lower() == 'body'), 0)
def find_world(name):
    out = {}
    def w(i, M):
        n = gl['nodes'][i]; M2 = M @ mat(n)
        if n.get('name') == name: out['m'] = M2
        for c in n.get('children', []): w(c, M2)
    for r in gl['scenes'][0]['nodes']: w(r, np.eye(4))
    return out['m'][:3, 3]

def bbox(group):
    vs = []
    for name, g, M, mi in parts:
        if g != group: continue
        for p in gl['meshes'][mi]['primitives']:
            v = acc(p['attributes']['POSITION']); vs.append((M @ np.c_[v, np.ones(len(v))].T).T[:, :3])
    v = np.vstack(vs); return v.min(0), v.max(0)

# the character faces +Z; his left is +X. The source's "leftArm" may sit on either side: go by position
groups = {g for _, g, _, _ in parts}
arm_groups = [g for g in groups if g and g.lower() in ('leftarm', 'rightarm')]
leg_groups = [g for g in groups if g and g.lower() in ('leftleg', 'rightleg')]
head_groups = [g for g in groups if g and g.lower() in ('head', 'eyes', 'jaw', 'upperlip', 'lowerlip')]
side_of = {}
for g in arm_groups + leg_groups:
    lo, hi = bbox(g); side_of[g] = 'L' if (lo[0] + hi[0]) / 2 > 0 else 'R'

piv = {}
NAMED = not arm_groups
if NAMED:
    head_groups = [g for g in groups if g and g.lower() == 'head']
    def pbox(rx, side):
        vs = []
        for name, g, M, mi in parts:
            if g in head_groups or not __import__('re').match(rx, name.replace('weapon ', ''), __import__('re').I): continue
            for pp in gl['meshes'][mi]['primitives']:
                v = acc(pp['attributes']['POSITION']); w = (M @ np.c_[v, np.ones(len(v))].T).T[:, :3]
                if (w[:, 0].mean() > 0) == (side == 'L'): vs.append(w)
        v = np.vstack(vs); return v.min(0), v.max(0)
    for s_ in 'LR':
        lo, hi = pbox(r'^upper arm', s_); cx = (lo[0] + hi[0]) / 2
        piv['UpperArm_' + s_] = np.array([cx, hi[1] - 0.05, 0.0])
        lo2, hi2 = pbox(r'^elbow', s_); piv['LowerArm_' + s_] = np.array([(lo2[0] + hi2[0]) / 2, (lo2[1] + hi2[1]) / 2, 0.0])
        lo3, hi3 = pbox(r'^hand', s_); piv['Hand_' + s_] = np.array([(lo3[0] + hi3[0]) / 2, hi3[1] - 0.05, 0.05])
        lo4, hi4 = pbox(r'^thigh', s_); piv['UpperLeg_' + s_] = np.array([(lo4[0] + hi4[0]) / 2, hi4[1] - 0.12, 0.0])
        lo5, hi5 = pbox(r'^knee rim', s_); piv['LowerLeg_' + s_] = np.array([(lo5[0] + hi5[0]) / 2, (lo5[1] + hi5[1]) / 2, 0.02])
        lo6, hi6 = pbox(r'^boot -?1$', s_); piv['Foot_' + s_] = np.array([(lo6[0] + hi6[0]) / 2, hi6[1] - 0.08, 0.0])
    hp = find_world(head_groups[0]) if head_groups else np.array([0, 3.1, 0])
    hip_y = piv['UpperLeg_L'][1]
    piv['Hips'] = np.array([0, hip_y + 0.08, 0.0]); piv['Spine'] = np.array([0, hip_y + 0.25, 0.0])
    piv['Neck'] = np.array([0, hp[1] - 0.15, 0.0]); piv['Head'] = np.array([0, hp[1], 0.0])
head_p = None if NAMED else find_world('head')
hip_y = hip_y if NAMED else None
for g in ([] if NAMED else leg_groups):
    p = find_world(g); s = side_of[g]; lo, hi = bbox(g)
    piv['UpperLeg_' + s] = np.array([p[0], p[1], 0.0])
    L = p[1] - lo[1]
    piv['LowerLeg_' + s] = np.array([p[0], p[1] - L * 0.5, 0.02])
    piv['Foot_' + s] = np.array([p[0], lo[1] + L * 0.08, 0.0])
    hip_y = p[1]
arm_len = {}
for g in ([] if NAMED else arm_groups):
    p = find_world(g); s = side_of[g]; lo, hi = bbox(g)
    # the hand ends where the arm's own pieces end, not where a held weapon does
    ys = []
    for name, gg, M, mi in parts:
        if gg != g or 'weapon' in name.lower() or 'staff' in name.lower() or 'blade' in name.lower(): continue
        for pp in gl['meshes'][mi]['primitives']:
            v = acc(pp['attributes']['POSITION']); ys.append((M @ np.c_[v, np.ones(len(v))].T).T[:, 1].min())
    lowest = np.percentile(ys, 5) if ys else lo[1]
    L = p[1] - lowest; arm_len[s] = L
    piv['UpperArm_' + s] = np.array([p[0], p[1], 0.0])
    piv['LowerArm_' + s] = np.array([p[0] + np.sign(p[0]) * 0.05, p[1] - L * 0.45, 0.0])
    piv['Hand_' + s] = np.array([p[0] + np.sign(p[0]) * 0.07, p[1] - L * 0.82, 0.05])
if not NAMED:
    neck_y = head_p[1]
    piv['Hips'] = np.array([0, hip_y + 0.08, 0.0])
    piv['Spine'] = np.array([0, hip_y + 0.25, 0.0])
    piv['Neck'] = np.array([0, neck_y - 0.15, 0.0])
    piv['Head'] = np.array([0, neck_y, 0.0])

BONES = [('Hips', None), ('Spine', 'Hips'), ('Neck', 'Spine'), ('Head', 'Neck'),
         ('UpperArm_L', 'Spine'), ('LowerArm_L', 'UpperArm_L'), ('Hand_L', 'LowerArm_L'),
         ('UpperArm_R', 'Spine'), ('LowerArm_R', 'UpperArm_R'), ('Hand_R', 'LowerArm_R'),
         ('UpperLeg_L', 'Hips'), ('LowerLeg_L', 'UpperLeg_L'), ('Foot_L', 'LowerLeg_L'),
         ('UpperLeg_R', 'Hips'), ('LowerLeg_R', 'UpperLeg_R'), ('Foot_R', 'LowerLeg_R')]
names = [b[0] for b in BONES]; idx = {n: k for k, n in enumerate(names)}; parent = dict(BONES)

def bone_for(name, group, c):
    nl = name.lower()
    if NAMED:
        sd = 'L' if c[0] > 0 else 'R'
        if group in head_groups: return 'Head'
        if nl.startswith(('shoulder', 'upper arm')): return 'UpperArm_' + sd
        if nl.startswith(('elbow', 'gauntlet')): return 'LowerArm_' + sd
        if nl.startswith(('hand', 'finger', 'thumb')): return 'Hand_' + sd
        if nl.startswith('thigh'): return 'UpperLeg_' + sd
        if nl.startswith(('knee', 'shin')): return 'LowerLeg_' + sd
        if nl.startswith('boot'): return 'Foot_' + sd
        if nl.startswith('belt'): return 'Hips'
        return 'Spine'
    if group in head_groups: return 'Head'
    if group in arm_groups:
        s = side_of[group]; t = (piv['UpperArm_' + s][1] - c[1]) / arm_len[s]
        if 'weapon' in nl or 'staff' in nl or 'blade' in nl: return 'Hand_' + s
        return 'UpperArm_' + s if t < 0.42 else 'LowerArm_' + s if t < 0.8 else 'Hand_' + s
    if group in leg_groups:
        s = side_of[group]; hy = piv['UpperLeg_' + s][1]; ky = piv['LowerLeg_' + s][1]; fy = piv['Foot_' + s][1]
        return 'UpperLeg_' + s if c[1] > ky + 0.05 else 'LowerLeg_' + s if c[1] > fy + 0.12 else 'Foot_' + s
    if group and ('weapon' in group.lower()):
        return 'Hand_R'
    if group and 'cape' in group.lower(): return 'Spine'
    if c[1] < piv['Hips'][1] + 0.12: return 'Hips'
    return 'Spine'

# identical materials (the source has one per part) are folded together, so parts merge by look
mats_src = gl.get('materials', []); uniq = {}; new_mats = []; matkey = {}
for k, m in enumerate(mats_src):
    sig = json.dumps({x: y for x, y in m.items() if x != 'name'}, sort_keys=True)
    if sig not in uniq: uniq[sig] = len(new_mats); new_mats.append(m)
    matkey[k] = uniq[sig]
# bake, bind, and merge per material
merged = {}
for name, group, M, mi in parts:
    Nm = np.linalg.inv(M[:3, :3]).T
    for p in gl['meshes'][mi]['primitives']:
        if p.get('mode', 4) != 4: continue
        v = acc(p['attributes']['POSITION']); w = (M @ np.c_[v, np.ones(len(v))].T).T[:, :3]
        nrm = acc(p['attributes']['NORMAL']) if 'NORMAL' in p['attributes'] else None
        if nrm is not None:
            nrm = nrm @ Nm.T; nrm /= np.maximum(1e-9, np.linalg.norm(nrm, axis=1, keepdims=True))
        ind = acc(p['indices']).reshape(-1) if 'indices' in p else np.arange(len(v))
        if np.linalg.det(M[:3, :3]) < 0: ind = ind.reshape(-1, 3)[:, ::-1].reshape(-1)
        c = (w.min(0) + w.max(0)) / 2
        b = bone_for(name, group, c)
        key = matkey.get(p.get('material', -1), -1)
        m = merged.setdefault(key, {'pos': [], 'nrm': [], 'ind': [], 'jnt': [], 'n': 0})
        m['ind'].append(ind + m['n']); m['pos'].append(w * S)
        m['nrm'].append(nrm if nrm is not None else np.zeros_like(w))
        m['jnt'].append(np.full(len(w), idx[b])); m['n'] += len(w)

# write a fresh GLB
out = bytearray(); views = []; accs = []
def view(raw, target=None):
    while len(out) % 4: out.append(0)
    off = len(out); out.extend(raw); v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(raw)}
    if target: v['target'] = target
    views.append(v); return len(views) - 1
def accessor(arr, ctype, typ, target=None, minmax=False):
    raw = arr.tobytes(); v = view(raw, target)
    a = {'bufferView': v, 'componentType': ctype, 'count': len(arr), 'type': typ}
    if minmax: a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
    accs.append(a); return len(accs) - 1

VCOL = '--vcolor' in sys.argv
if VCOL:   # one primitive, materials folded into vertex colours (for crowds: one draw call per body)
    allm = {'pos': [], 'nrm': [], 'ind': [], 'jnt': [], 'col': [], 'n': 0}
    for key, m in merged.items():
        mat_ = new_mats[key] if key != -1 else {}
        bc = mat_.get('pbrMetallicRoughness', {}).get('baseColorFactor', [0.8, 0.8, 0.8, 1])
        n0 = allm['n']
        for ind in m['ind']: allm['ind'].append(ind + n0)
        allm['pos'] += m['pos']; allm['nrm'] += m['nrm']; allm['jnt'] += m['jnt']; allm['col'].append(np.tile(bc[:3], (m['n'], 1)))
        allm['n'] += m['n']
    merged = {0: allm}
    new_mats = [{'name': 'Body', 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1], 'metallicFactor': 0.35, 'roughnessFactor': 0.55}}]
prims = []
for key, m in merged.items():
    pos = np.vstack(m['pos']).astype('<f4'); nrm = np.vstack(m['nrm']).astype('<f4')
    ind = np.concatenate(m['ind']).astype('<u4'); jn = np.concatenate(m['jnt'])
    J = np.zeros((len(jn), 4), '<u1'); J[:, 0] = jn; W = np.zeros((len(jn), 4), '<f4'); W[:, 0] = 1
    pr = {'attributes': {'POSITION': accessor(pos, 5126, 'VEC3', 34962, True), 'NORMAL': accessor(nrm, 5126, 'VEC3', 34962),
                         'JOINTS_0': accessor(J, 5121, 'VEC4', 34962), 'WEIGHTS_0': accessor(W, 5126, 'VEC4', 34962)},
          'indices': accessor(ind, 5125, 'SCALAR', 34963)}
    if VCOL: pr['attributes']['COLOR_0'] = accessor(np.vstack(m['col']).astype('<f4'), 5126, 'VEC3', 34962)
    if key != -1: pr['material'] = key
    prims.append(pr)

nodes = [{'name': gl['nodes'][gl['scenes'][0]['nodes'][0]].get('name', 'Character'), 'children': [1, 2]}, {'name': 'Body', 'mesh': 0, 'skin': 0}]
first = len(nodes)
for n in names:
    p = parent[n]; t = (piv[n] - (piv[p] if p else 0)) * S
    nodes.append({'name': n, 'translation': [round(float(x), 6) for x in t]})
for n in names:
    p = parent[n]
    if p: nodes[first + idx[p]].setdefault('children', []).append(first + idx[n])
nodes[0]['children'] = [1, first + idx['Hips']]
ibm = np.zeros((len(names), 16), '<f4')
for k, n in enumerate(names):
    m4 = np.eye(4, dtype='<f4'); m4[0:3, 3] = -piv[n] * S; ibm[k] = m4.T.reshape(-1)
ibv = view(ibm.tobytes()); accs.append({'bufferView': ibv, 'componentType': 5126, 'count': len(names), 'type': 'MAT4'})
G = {'asset': {'version': '2.0', 'generator': 'rig_parts.py (16-bone armature, merged per material)'},
     'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': nodes, 'meshes': [{'name': 'Body', 'primitives': prims}],
     'skins': [{'name': 'Armature', 'joints': [first + k for k in range(len(names))], 'skeleton': first + idx['Hips'], 'inverseBindMatrices': len(accs) - 1}],
     'materials': new_mats, 'accessors': accs, 'bufferViews': views, 'buffers': [{'byteLength': len(out)}]}
for k in ('textures', 'images', 'samplers'):
    if k in gl: raise SystemExit('textured source not supported: ' + k)
js = json.dumps(G, separators=(',', ':')).encode()
while len(js) % 4: js += b' '
while len(out) % 4: out.append(0)
glb = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(out), 0x004E4942) + bytes(out)
open(dst, 'wb').write(glb)
print(dst, len(glb), 'bytes,', len(prims), 'materials, pivots:', {k: (v * S).round(3).tolist() for k, v in piv.items() if k in ('Hips', 'Head', 'UpperArm_L', 'Hand_L', 'Foot_L')}, 'sides', side_of)
