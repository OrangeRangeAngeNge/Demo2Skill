"""Small visual-to-robot contract: explicit bodies, local meshes and source-frame cameras."""
from pathlib import Path
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
import numpy as np
from ego2skill.tools.io import read, write, file_hash
from ego2skill.dataset import inspect
from .scene import validate

_OPTION_KEYS = (
    'timestep', 'integrator', 'iterations', 'tolerance', 'cone', 'jacobian',
    'noslip_iterations', 'noslip_tolerance', 'impratio', 'o_solref', 'o_solimp',
    'o_margin', 'gravity',
)
_GEOM_KEYS = ('condim', 'solref', 'solimp', 'margin', 'gap', 'priority', 'solmix')


def workspace(path):
    path = Path(path).resolve()
    return path / 'workspace' if (path / 'workspace/camera.json').is_file() else path


def extract_simulation_physics(xml_path):
    """Extract solver <option> and contact defaults/overrides from a reconstruction simulation XML."""
    xml_path = Path(xml_path)
    if not xml_path.is_file():
        return {}
    root = ET.parse(xml_path).getroot()
    phys = {}
    opt = root.find('option')
    if opt is not None:
        attrs = {k: v for k, v in opt.attrib.items() if k in _OPTION_KEYS}
        if attrs:
            phys['option'] = attrs
        flag = opt.find('flag')
        if flag is not None and flag.attrib:
            phys['option_flag'] = dict(flag.attrib)
    dgeom = root.find('default/geom')
    base_geom = {k: v for k, v in dgeom.attrib.items() if k in _GEOM_KEYS} if dgeom is not None else {}
    if base_geom:
        phys['default_geom'] = base_geom
    body_geoms = {}
    for body in root.findall('.//worldbody//body'):
        bname = body.get('name')
        if not bname:
            continue
        overrides = {}
        cidx = 0
        for gm in body.findall('geom'):
            if gm.get('contype', '1') == '0' and gm.get('conaffinity', '1') == '0':
                continue
            ov = {k: v for k, v in gm.attrib.items() if k in _GEOM_KEYS and base_geom.get(k) != v}
            if ov:
                overrides[str(cidx)] = ov
            cidx += 1
        if overrides:
            body_geoms[bname] = overrides
    if body_geoms:
        phys['body_geoms'] = body_geoms
    return phys


def isolate_model_assets(model, asset_dir):
    """Copy external meshes/textures referenced by general_scene into asset_dir and rewrite paths."""
    asset_dir = Path(asset_dir).resolve()
    asset_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for body in model.get('bodies', []):
        for geom in body.get('geoms', []) + body.get('visual_meshes', []):
            for key in ('mesh_file', 'blender_mesh', 'texture_file'):
                if key not in geom or not geom[key]:
                    continue
                src = Path(geom[key]).resolve()
                if not src.is_file():
                    raise FileNotFoundError(src)
                if src not in copied:
                    digest = hashlib.sha256(str(src).encode()).hexdigest()[:10]
                    dst = asset_dir / f'{digest}_{src.name}'
                    if src != dst and not dst.exists():
                        shutil.copy2(src, dst)
                    copied[src] = str(dst)
                geom[key] = copied[src]
    return model


def load(work, frame_count=None):
    work = Path(work).resolve()
    camera = read(work / 'camera.json')
    pose = np.asarray(camera['world_from_camera_opencv'], float)
    k = np.asarray(camera.get('intrinsics', camera.get('K')), float)
    from ego2skill.tools.camera import project_world
    project_world([], pose, k)
    if not np.allclose(pose[3], [0, 0, 0, 1]) or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(pose[:3, :3]) < .99:
        raise ValueError('Reference camera must be a rigid OpenCV camera-to-world transform')
    if min(camera['width'], camera['height'], k[0, 0], k[1, 1]) <= 0:
        raise ValueError('Invalid image size or focal length')
    model = read(work / 'general_scene.json')
    # Derive the compiler camera; no camera fitting, axis/scale correction or rendering.
    model['camera'] = dict(position_m=pose[:3, 3].tolist(), look_at_m=(pose[:3, 3] + pose[:3, 2]).tolist(),
                           up=(-pose[:3, 1]).tolist(), fovy_deg=float(np.rad2deg(2*np.arctan(camera['height']/(2*k[1, 1])))),
                           intrinsics=dict(width=camera['width'], height=camera['height'], fx=k[0, 0], fy=k[1, 1], cx=k[0, 2], cy=k[1, 2]))
    for body in model['bodies']:
        for geom in body['geoms'] + body.get('visual_meshes', []):
            for key in ('mesh_file', 'blender_mesh', 'texture_file'):
                if key in geom:
                    path = (work / geom[key]).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    geom[key] = str(path)
    if not model.get('simulation_physics'):
        phys = extract_simulation_physics(work / 'simulation/scene.xml')
        if phys:
            model['simulation_physics'] = phys
    model = validate(model)
    track = read(work / 'camera_track.json')
    rows = track['frames']
    expected = frame_count if frame_count is not None else len(rows)
    if [r['frame_id'] for r in rows] != list(range(expected)):
        raise ValueError('Camera track must cover every source frame in order, no silent fallback')
    for row in rows:
        t = np.asarray(row['camera_to_world'], float)
        pixel_k = np.asarray(row['pixel_K'], float)
        project_world([], t, pixel_k)
        if not np.allclose(t[3], [0, 0, 0, 1]) or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(t[:3, :3]) < .99:
            raise ValueError('Nonrigid source camera')
        if row['image_size'] != [camera['width'], camera['height']] or min(pixel_k[0, 0], pixel_k[1, 1]) <= 0 or not row.get('camera_estimation_source'):
            raise ValueError('Missing camera provenance or mismatched source resolution')
    if not rows or not np.allclose(rows[0]['camera_to_world'], pose, atol=1e-5) or not np.allclose(rows[0]['pixel_K'], k, atol=1e-4):
        raise ValueError('First source camera disagrees with visual scene camera')
    return model, track


def publish(work, output, video):
    work, output = Path(work).resolve(), Path(output).resolve()
    info = inspect(video, output)
    if (work / 'source/video.mp4').is_file() and file_hash(work / 'source/video.mp4') != info['sha256']:
        raise ValueError('Visual reconstruction belongs to a different source video')
    model, track = load(work, info['frames'])
    if [info['width'], info['height']] != track['frames'][0]['image_size']:
        raise ValueError('Source-video dimensions disagree with visual cameras')
    isolate_model_assets(model, output / 'assets')
    write(output / 'general_scene.json', model)
    cameras = write(output / 'camera_track.json', track)
    write(output / 'camera_inputs.json', dict(video_sha256=info['sha256'], inputs=dict(camera_poses=cameras, camera_image_size=[info['width'], info['height']])))
    write(output / 'handoff.json', dict(source_video_sha256=info['sha256'], camera_count=len(track['frames']),
          transform='identity: authored native metric Z-up; OpenCV camera poses unchanged',
          physics_preserved=bool(model.get('simulation_physics')), physics_success=False))
    return model


if __name__ == '__main__':
    import sys
    root = Path(sys.argv[1]).resolve().parent
    model, _ = load(root)
    print(json.dumps(dict(bodies=len(model["bodies"]), valid=True, physics_verified=False)))
