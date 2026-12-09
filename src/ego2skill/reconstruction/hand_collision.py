"""Replace Sharpa hand collision proxies with CoACD convex collision meshes.

By default, convex collision parts are decomposed directly from the Sharpa Wave
MJCF STL meshes already referenced in the assembled scene (no external URDF
archive required). An optional custom URDF ZIP archive can still be supplied via
`archive` or `DEMO2SKILL_HAND_COLLISION_ARCHIVE`.
"""
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def origin(element):
    transform = np.eye(4)
    if element is not None:
        transform[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        transform[:3, :3] = Rotation.from_euler('xyz', np.fromstring(
            element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return transform


def link_frames(urdf, root_name):
    children, parents = {}, {}
    for joint in urdf.findall('joint'):
        parent = joint.find('parent').get('link')
        child = joint.find('child').get('link')
        children.setdefault(parent, []).append(joint)
        parents[child] = parent
    frames = {root_name: np.eye(4)}
    def visit(name):
        for joint in children.get(name, []):
            child = joint.find('child').get('link')
            frames[child] = frames[name] @ origin(joint.find('origin'))
            visit(child)
    visit(root_name)
    return frames, parents


def convex_parts(blob, cache):
    """Persistent source-derived collision parts, never a silent single hull."""
    import coacd
    import trimesh
    digest = hashlib.sha256(blob).hexdigest()
    folder = cache / ('coacd-v2-' + digest)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = folder / 'parts.json'
        if manifest.exists():
            result = json.loads(manifest.read_text())
            if all((folder / name).is_file() for name in result['files']):
                return folder, result
        source = trimesh.load(io.BytesIO(blob), file_type='stl', process=True)
        if not isinstance(source, trimesh.Trimesh) or not len(source.faces):
            raise ValueError('Collision source is not a triangle mesh')
        (folder / 'source.STL').write_bytes(blob)
        coacd.set_log_level('error')
        parts = coacd.run_coacd(coacd.Mesh(source.vertices, source.faces),
            threshold=.03, max_convex_hull=48, resolution=1000, mcts_nodes=8,
            mcts_iterations=15, mcts_max_depth=2, seed=0)
        if not parts:
            raise ValueError('Collision decomposition returned no parts')
        files = []
        for i, (vertices, faces) in enumerate(parts):
            name = f'part_{i:03d}.obj'
            trimesh.Trimesh(vertices, faces, process=False).export(folder / name)
            files.append(name)
        result = dict(source_sha256=digest, files=files,
            source_vertices=len(source.vertices), source_faces=len(source.faces),
            threshold=.03, max_convex_hull=48, backend='CoACD convex decomposition of Sharpa STL',
            limitation='Convex decomposition approximates source surfaces; not triangle-exact concave collision')
        temporary = manifest.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2))
        temporary.replace(manifest)
        return folder, result


def _resolve_mesh_path(scene_path, file_attr):
    p = Path(file_attr)
    if p.is_absolute():
        return p
    return (scene_path.parent / p).resolve()


def _prefer_collision_stl(stl_path):
    """Prefer a matching simplified collision STL beside *_visual.STL when present."""
    stem = stl_path.stem
    lower = stem.lower()
    if '_visual' not in lower:
        return stl_path
    idx = lower.index('_visual')
    candidate_stem = stem[:idx] + stem[idx + len('_visual'):]
    for candidate in stl_path.parent.iterdir():
        if candidate.is_file() and candidate.suffix.lower() == '.stl' and candidate.stem.lower() == candidate_stem.lower():
            return candidate
    return stl_path


def _apply_from_scene_mjcf(path, root, assets, model, cache):
    """Decompose hand link STL meshes already referenced in the assembled MJCF."""
    mesh_elements = {m.get('name'): m for m in assets.findall('mesh') if m.get('name')}
    report = dict(source='sharpa_wave_mjcf_stls', controller_and_joint_frames_changed=False, collisions=[])

    for body in root.findall('.//body'):
        body_name = body.get('name') or ''
        if not body_name.startswith(('left__', 'right__')):
            continue
        prefix, short_body = body_name.split('__', 1)
        prefix = prefix + '__'

        # Record visual mesh geoms on this hand body before stripping collision proxies.
        visual_mesh_geoms = []
        geoms = list(body.findall('geom'))
        bid = model.body(body_name).id
        for local_index, geom in enumerate(geoms):
            geom_name = geom.get('name')
            gid = model.geom(geom_name).id if geom_name else int(model.body_geomadr[bid]) + local_index
            is_collision = bool(model.geom_contype[gid] or model.geom_conaffinity[gid])
            mesh_ref = geom.get('mesh')
            if not is_collision and mesh_ref and mesh_ref in mesh_elements:
                visual_mesh_geoms.append((geom, mesh_elements[mesh_ref]))

        if not visual_mesh_geoms:
            continue

        # Remove existing capsule/cylinder/proxy collision geoms on this hand body.
        for local_index, geom in enumerate(geoms):
            geom_name = geom.get('name')
            gid = model.geom(geom_name).id if geom_name else int(model.body_geomadr[bid]) + local_index
            if model.geom_contype[gid] or model.geom_conaffinity[gid]:
                body.remove(geom)

        for index, (vgeom, mesh_el) in enumerate(visual_mesh_geoms):
            file_attr = mesh_el.get('file')
            if not file_attr:
                continue
            stl_path = _resolve_mesh_path(path, file_attr)
            if not stl_path.is_file():
                raise FileNotFoundError(f'Missing Sharpa hand STL mesh: {stl_path}')
            source_stl = _prefer_collision_stl(stl_path)
            is_elastomer = 'elastomer' in source_stl.name.lower() or 'elastomer' in (mesh_el.get('name') or '').lower()
            folder, decomposition = convex_parts(source_stl.read_bytes(), cache)
            pos = vgeom.get('pos', '0 0 0')
            quat = vgeom.get('quat', '1 0 0 0')
            scale = mesh_el.get('scale', '1 1 1')
            tag = f'{short_body}_elastomer' if is_elastomer else short_body
            for part, filename in enumerate(decomposition['files']):
                gname = f'{prefix}actual_{tag}_{index}_{part}'
                ET.SubElement(assets, 'mesh', name=gname, file=str(folder / filename), scale=scale)
                ET.SubElement(body, 'geom', name=gname, type='mesh', mesh=gname,
                    pos=pos, quat=quat,
                    density='0', group='3', contype='1', conaffinity='1',
                    friction='1 .005 .0001', condim='3',
                    solref='.06 .9' if is_elastomer else '.01 1',
                    rgba='.2 .6 .2 .25')
            report['collisions'].append(dict(
                body=body_name,
                source_mesh=str(source_stl),
                is_elastomer=is_elastomer,
                pos=pos,
                quat=quat,
                **decomposition))
    return report


def _apply_from_urdf_archive(path, root, assets, model, archive, cache):
    """Optional path: decompose collision meshes from a user-supplied URDF ZIP archive."""
    archive = Path(archive).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f'Hand collision archive missing: {archive}')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bodies = {b.get('name'): b for b in root.findall('.//body')}
    report = dict(archive=str(archive), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  controller_and_joint_frames_changed=False, collisions=[])
    with zipfile.ZipFile(archive) as bundle:
        names = [n for n in bundle.namelist() if not n.startswith('__MACOSX/')]
        urdfs = [n for n in names if n.endswith('.urdf')]
        if len(urdfs) != 1:
            raise ValueError('Expected exactly one robot URDF in archive')
        urdf = ET.fromstring(bundle.read(urdfs[0]))
        links = {link.get('name'): link for link in urdf.findall('link')}
        for side in ('left', 'right'):
            base_name = side + '_hand_C_MC'; prefix = side + '__'
            frames, parents = link_frames(urdf, base_name)
            base_id = model.body(prefix + base_name).id
            base = np.eye(4); base[:3, :3] = data.xmat[base_id].reshape(3, 3)
            base[:3, 3] = data.xpos[base_id]
            inverse_base = np.linalg.inv(base)
            current = {}
            for name in frames:
                if prefix + name not in bodies:
                    continue
                bid = model.body(prefix + name).id
                transform = np.eye(4); transform[:3, :3] = data.xmat[bid].reshape(3, 3)
                transform[:3, 3] = data.xpos[bid]
                current[name] = inverse_base @ transform
                if np.linalg.norm(current[name][:3, 3] - frames[name][:3, 3]) > 1e-5:
                    raise ValueError('URDF/runtime link origin mismatch: ' + name)
            for joint in urdf.findall('joint'):
                child = joint.find('child').get('link')
                if child not in frames or joint.get('type') == 'fixed':
                    continue
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + joint.get('name'))
                if jid < 0:
                    raise ValueError('URDF/runtime joint missing: ' + joint.get('name'))
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                expected = frames[child][:3, :3] @ axis
                actual = inverse_base[:3, :3] @ data.xaxis[jid]
                anchor = inverse_base[:3, :3] @ data.xanchor[jid] + inverse_base[:3, 3]
                if np.dot(expected, actual) < .99999 or np.linalg.norm(anchor - frames[child][:3, 3]) > 1e-5:
                    raise ValueError('URDF/runtime joint frame mismatch: ' + joint.get('name'))
            for name in current:
                body = bodies[prefix + name]
                for local_index, geom in enumerate(list(body.findall('geom'))):
                    geom_name = geom.get('name')
                    gid = model.geom(geom_name).id if geom_name else int(model.body_geomadr[model.body(prefix + name).id]) + local_index
                    if model.geom_contype[gid] or model.geom_conaffinity[gid]:
                        body.remove(geom)
            for link_name, frame in frames.items():
                owner = link_name
                while owner not in current:
                    owner = parents[owner]
                body = bodies[prefix + owner]
                for index, collision in enumerate(links[link_name].findall('collision')):
                    mesh = collision.find('geometry/mesh')
                    if mesh is None:
                        raise ValueError('Expected actual URDF mesh collision: ' + link_name)
                    suffix = mesh.get('filename').split('/meshes/', 1)[-1]
                    matches = [n for n in names if n.endswith('/meshes/' + suffix)]
                    if len(matches) != 1:
                        raise ValueError('Missing/ambiguous archive mesh: ' + suffix)
                    folder, decomposition = convex_parts(bundle.read(matches[0]), cache)
                    transform = np.linalg.inv(current[owner]) @ frame @ origin(collision.find('origin'))
                    quat = Rotation.from_matrix(transform[:3, :3]).as_quat()
                    scale = mesh.get('scale', '1 1 1')
                    for part, filename in enumerate(decomposition['files']):
                        name = f'{prefix}actual_{link_name}_{index}_{part}'
                        ET.SubElement(assets, 'mesh', name=name, file=str(folder / filename), scale=scale)
                        ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name,
                            pos=' '.join(map(str, transform[:3, 3])),
                            quat=' '.join(map(str, np.r_[quat[3], quat[:3]])),
                            density='0', group='3', contype='1', conaffinity='1',
                            friction='1 .005 .0001', condim='3',
                            solref='.06 .9' if 'elastomer' in link_name else '.01 1',
                            rgba='.2 .6 .2 .25')
                    report['collisions'].append(dict(link=link_name, owner=prefix + owner,
                        archive_mesh=matches[0], transform_to_runtime_body=transform.tolist(),
                        **decomposition))
    return report


def apply(path, archive=None, cache=None):
    """Update an assembled scene in place; save source/frame audit beside it."""
    path = Path(path).resolve()
    archive = archive or os.environ.get('DEMO2SKILL_HAND_COLLISION_ARCHIVE') or os.environ.get('EGO2SKILL_HAND_COLLISION_ARCHIVE')
    cache = cache or os.environ.get('DEMO2SKILL_HAND_COLLISION_CACHE') or os.environ.get('EGO2SKILL_HAND_COLLISION_CACHE')
    cache = Path(cache).resolve() if cache else (Path.home() / '.cache/demo2skill/sharpa_collision').resolve()

    tree = ET.parse(path); root = tree.getroot(); assets = root.find('asset')
    model = mujoco.MjModel.from_xml_path(str(path))
    if archive:
        report = _apply_from_urdf_archive(path, root, assets, model, archive, cache)
    else:
        report = _apply_from_scene_mjcf(path, root, assets, model, cache)

    # Existing explicit hand/object contact pairs may reference deleted proxies.
    surviving = {g.get('name') for g in root.findall('.//geom')}
    contact = root.find('contact')
    if contact is not None:
        for node in list(contact):
            if node.tag == 'pair' and any(node.get(k) not in surviving for k in ('geom1', 'geom2')):
                contact.remove(node)
    tree.write(path, encoding='unicode')
    # Compile the exact output before allowing scene assembly to proceed.
    compiled = mujoco.MjModel.from_xml_path(str(path))
    report['compiled_hand_collision_geoms'] = int(sum(
        compiled.geom_contype[i] != 0 and 'actual_' in (compiled.geom(i).name or '')
        for i in range(compiled.ngeom)))
    (path.parent / 'hand_collision_provenance.json').write_text(json.dumps(report, indent=2))
    return report


def pad_support(model, geoms, normal_local):
    """Ray-exit point on the union of actual distal-pad collision meshes."""
    triangles, owners, vertices = [], [], []
    for geom in geoms:
        if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            raise ValueError('Actual pad support requires mesh collision components')
        mesh = int(model.geom_dataid[geom]); va = int(model.mesh_vertadr[mesh])
        v = model.mesh_vert[va:va + int(model.mesh_vertnum[mesh])].astype(float)
        q = model.geom_quat[geom]
        rotation = Rotation.from_quat(np.r_[q[1:], q[0]]).as_matrix()
        v = v @ rotation.T + model.geom_pos[geom]
        fa = int(model.mesh_faceadr[mesh])
        faces = model.mesh_face[fa:fa + int(model.mesh_facenum[mesh])]
        vertices.append(v); triangles.extend(v[faces]); owners.extend([geom] * len(faces))
    vertices = np.concatenate(vertices); origin_point = vertices.mean(axis=0)
    normal = np.asarray(normal_local, dtype=float); normal /= np.linalg.norm(normal)
    tri = np.asarray(triangles); e1 = tri[:, 1] - tri[:, 0]; e2 = tri[:, 2] - tri[:, 0]
    h = np.cross(np.broadcast_to(normal, e2.shape), e2)
    det = np.einsum('ij,ij->i', e1, h); valid = np.abs(det) > 1e-14
    inverse = np.divide(1., det, out=np.zeros_like(det), where=valid)
    s = origin_point - tri[:, 0]; u = np.einsum('ij,ij->i', s, h) * inverse
    q = np.cross(s, e1); v = q @ normal * inverse
    distance = np.einsum('ij,ij->i', e2, q) * inverse
    valid &= (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (distance >= 0)
    if not np.any(valid):
        raise ValueError('No actual pad surface intersects the flexion support ray')
    index = int(np.argmax(np.where(valid, distance, -np.inf)))
    return int(owners[index]), origin_point + float(distance[index]) * normal
