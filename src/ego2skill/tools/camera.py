"""Read-only reconstruction calibration and reproducible same-frame node evidence."""
import json
from .io import dump

from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from .io import read, write, array, scene
from .contracts import binding, state_key
from ego2skill.tools.io import file_hash


@lru_cache(maxsize=4)
def _digest(path, size, mtime, ctime):
    return file_hash(path)


def video_hash(path):
    stat = Path(path).stat()
    return _digest(str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def prepare(context, reconstruction, output):
    root = Path(reconstruction)
    if not root.is_dir():
        return {}
    digest = video_hash(context['video']); inputs = {}
    published = root / 'camera_inputs.json'
    if published.is_file():
        record = read(published)
        if record.get('video_sha256') != digest:
            raise ValueError('Published cameras belong to another video')
        inputs = record['inputs']
    else:
        for path in (root / 'modeling/source/input.json', root / 'input.json'):
            if path.is_file() and read(path).get('sha256') == digest:
                info = read(path)
                if info.get('multiview_evidence'):
                    inputs['multiview_evidence'] = info['multiview_evidence']
                registered = root / 'modeling/registration/cameras.json'
                manifest = root / 'vggt_manifest.json'
                if registered.is_file() and manifest.is_file() and read(manifest).get('video_sha256') == digest:
                    # Unlike the old helper, never write into the reused reconstruction.
                    inputs['camera_poses'] = write(Path(output) / 'camera_poses.json', registered_camera_track(read(registered)))
                dense = root / 'modeling/moge3/manifest.json'
                poses = root / 'modeling/poses.json'
                if poses.is_file() and dense.is_file() and read(dense).get('video_sha256') == digest:
                    inputs.update(camera_poses=str(poses), camera_image_size=[read(dense)['width'], read(dense)['height']])
                break
    for key in ('camera_poses', 'multiview_evidence'):
        if inputs.get(key):
            inputs[key] = write(Path(output) / (key + '.json'), read(inputs[key]))
    return dict(inputs, calibration_video_sha256=digest) if inputs else {}


def exact(context, frame):
    if context.get('calibration_video_sha256') != video_hash(context['video']):
        raise ValueError('Missing or mismatched source-video camera provenance')
    plan = dict(context)
    if plan.get('camera_poses'):
        raw = read(plan['camera_poses']); rows = raw.get('frames', []) if isinstance(raw, dict) else raw
        plan['contact_feedback_camera'] = {'frames': [dict(row, frame_id=row.get('frame', row.get('frame_id'))) for row in rows]}
        plan.pop('camera_poses')  # Do not fall back to raw sampled-record ordinals.
    calibration = source_camera(plan, Path('/nonexistent/minimal-camera-observation'), frame)
    if calibration is None:
        raise ValueError(f'No exact camera for source frame {frame}; no static fallback')
    if list(calibration['image_size']) != [context['width'], context['height']]:
        raise ValueError('Camera image size differs from source video')
    return calibration


def selection(context, event, answer):
    if not isinstance(answer, dict):
        raise ValueError('Expected node observation object')
    pixels = array(answer['nodes_2d'], (21, 2), '2D nodes')
    visible = answer['visible']
    if len(visible) != 21 or any(type(v) is not bool for v in visible):
        raise ValueError('Need 21 visibility flags')
    time = float(answer['frame_time'])
    if not np.isfinite(time):
        raise ValueError('Nonfinite observation time')
    frame = int(round(time * context['fps'])); time = frame / context['fps']
    lo, hi = event['observation_interval']
    if not lo-1e-9 <= time <= hi+1e-9:
        raise ValueError(f'Choose a frame inside this grasp observation interval {lo, hi}')
    if np.any(pixels < 0) or np.any(pixels >= [context['width'], context['height']]):
        raise ValueError('Node pixels outside original image')
    exact(context, frame)
    return dict(answer, frame=frame, frame_time=time, **binding(event))


def review(context, event, observation, nodes_world, output):
    """Create actual source/SIM images and projection diagnostics without moving objects."""
    import mujoco
    out = Path(output).resolve(); out.mkdir(parents=True, exist_ok=False)
    nodes = array(nodes_world, (21, 3), 'world nodes')
    calibration = exact(context, observation['frame'])
    projected = project_world(nodes, calibration['camera_to_world'], calibration['pixel_K'])
    if not np.isfinite(projected).all():
        raise ValueError('Reviewed nodes must lie in front of the source camera')
    cap = cv2.VideoCapture(context['video'])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, observation['frame']); ok, source = cap.read()
    finally:
        cap.release()
    if not ok:
        raise ValueError('Cannot decode selected source frame')
    s = scene(context); width, height = context['width'], context['height']
    s.m.vis.global_.offwidth = max(width, s.m.vis.global_.offwidth)
    s.m.vis.global_.offheight = max(height, s.m.vis.global_.offheight)
    with mujoco.Renderer(s.m, width=width, height=height) as renderer:
        renderer.update_scene(s.d, camera=context['camera'])
        configure(renderer, calibration, width, height)
        sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(source, .5, sim, .5, 0)
    for image in (source, overlay):
        for i, uv in enumerate(projected):
            cv2.circle(image, tuple(np.rint(uv).astype(int)), 3, (0, 255, 0), -1)
            if observation['visible'][i]:
                cv2.circle(image, tuple(np.rint(observation['nodes_2d'][i]).astype(int)), 3, (0, 0, 255), 1)
    for name, image in [('source', source), ('sim', sim), ('overlay', overlay)]:
        if not cv2.imwrite(str(out / f'{name}.png'), image):
            raise OSError('Cannot write node evidence')
    report = dict(binding(event), state_key=state_key(context), observation=observation,
                  nodes_world=nodes.tolist(), calibration=calibration,
                  projection_error_px=np.linalg.norm(projected-np.asarray(observation['nodes_2d']), axis=1).tolist(),
                  note='Projection is advisory; no physical qualification or inferred alignment success')
    write(out / 'review.json', report)
    return str(out)


def checked_review(context, event, observation, answer, work):
    if not isinstance(answer, dict) or not isinstance(answer.get('evaluation'), str) or not answer['evaluation']:
        raise ValueError('evaluation must name a completed node-review directory')
    path = Path(answer['evaluation']).resolve()
    if not path.is_relative_to(Path(work).resolve()):
        raise ValueError('Node review must belong to this grasp workspace')
    report = read(path / 'review.json')
    if binding(report) != binding(event) or report['state_key'] != state_key(context) or report['observation'] != observation:
        raise ValueError('Node review is for another grasp, frame or state')
    if report['calibration'] != exact(context, observation['frame']):
        raise ValueError('Node review camera differs from the selected frame')
    array(report['nodes_world'], (21, 3), 'reviewed nodes')
    for name in ('source', 'sim', 'overlay'):
        image = cv2.imread(str(path / f'{name}.png'))
        if image is None or image.shape[:2] != (context['height'], context['width']):
            raise ValueError('Missing or invalid node-review image')
    return report


def configure(renderer, calibration, width, height):
    """Input: source camera. Output: renderer camera at requested resolution."""
    t = np.asarray(calibration['camera_to_world']); k = np.asarray(calibration['pixel_K'], float).copy()
    original_width, original_height = calibration['image_size']
    k[0] *= width/original_width; k[1] *= height/original_height
    if abs(k[0, 1]) > 1e-8:
        raise ValueError('Skewed intrinsics unsupported')
    for gl in renderer.scene.camera:
        near = gl.frustum_near; gl.pos[:] = t[:3, 3]; gl.forward[:] = t[:3, 2]; gl.up[:] = -t[:3, 1]
        gl.frustum_top = near*(k[1, 2]+.5)/k[1, 1]
        gl.frustum_bottom = -near*(height-k[1, 2]-.5)/k[1, 1]
        gl.frustum_width = near*width/(2*k[0, 0]); gl.frustum_center = near*(width/2-k[0, 2]-.5)/k[0, 0]



def reconstruction_camera_inputs(reconstruction, video_sha256):
    """Forward published calibration only for the identical source video."""
    if not reconstruction:return {}
    root = Path(reconstruction)
    published=root/'camera_inputs.json'
    if published.is_file():
        record=json.loads(published.read_text())
        if video_sha256 and record.get('video_sha256')==video_sha256:
            inputs=record.get('inputs',{})
            if any(inputs.get(k) for k in ('camera_poses','multiview_evidence')):
                for key in ('camera_poses','multiview_evidence'):
                    if inputs.get(key) and not Path(inputs[key]).is_file():
                        raise ValueError(f'Reused camera artifact missing: {inputs[key]}')
                return inputs
    for path in (root/'modeling/source/input.json', root/'input.json'):
        if not path.is_file():
            continue
        info = json.loads(path.read_text())
        if not video_sha256 or info.get('sha256') != video_sha256:
            continue
        evidence = info.get('multiview_evidence')
        result = {}
        if evidence and Path(evidence).is_absolute() and Path(evidence).is_file():
            result['multiview_evidence'] = str(Path(evidence).resolve())
        # VGGT registration contains metric scene cameras, unlike raw VGGT poses.
        # Publish a frame-indexed track so grasp frames need not coincide with
        # the nine reconstruction review frames. Interpolation is explicit.
        registered = root/'modeling/registration/cameras.json'
        identity = root/'vggt_manifest.json'
        if registered.is_file() and identity.is_file() and json.loads(identity.read_text()).get('video_sha256') == video_sha256:
            poses = registered.with_name('pipeline_camera_poses.json')
            calibration = json.loads(registered.read_text())
            dump(poses, registered_camera_track(calibration))
            result.update(camera_poses=str(poses.resolve()),
                          camera_image_size=calibration['original_image_size'])
        # Dense reconstruction poses cover grasp frames omitted by sparse review views.
        poses = root/'modeling/poses.json'
        manifest = root/'modeling/moge3/manifest.json'
        if poses.is_file() and manifest.is_file():
            dense = json.loads(manifest.read_text())
            if dense.get('video_sha256') == video_sha256:
                result.update(camera_poses=str(poses.resolve()),
                              camera_image_size=[dense['width'], dense['height']])
        if result:
            return result
    return {}


def copy_camera_inputs(source, target, video_sha256):
    """Carry published calibration with reused assets, including nested episodes."""
    import shutil
    target=Path(target);target.mkdir(parents=True,exist_ok=True)
    inputs=reconstruction_camera_inputs(source,video_sha256)
    for key in ('camera_poses','multiview_evidence'):
        if inputs.get(key):
            src=Path(inputs[key]);dst=target/(key+'.json')
            if src.resolve()!=dst.resolve():shutil.copy2(src,dst)
            inputs[key]=str(dst.resolve())
    dump(target/'camera_inputs.json',dict(video_sha256=video_sha256,source=str(source),inputs=inputs))
    return inputs


def registered_camera_track(data):
    """Interpolate registered samples only inside their observed frame range."""
    from scipy.spatial.transform import Rotation, Slerp
    rows = sorted(data['frames'], key=lambda row: row['frame'])
    ids = np.asarray([row['frame'] for row in rows], int)
    frames = np.arange(ids[0], ids[-1]+1)
    transforms = np.asarray([row['camera_to_world'] for row in rows], float)
    rotations = (Slerp(ids, Rotation.from_matrix(transforms[:, :3, :3]))(frames).as_matrix()
                 if len(ids)>1 else transforms[:, :3, :3])
    intrinsics = np.asarray([row['intrinsics_original'] for row in rows], float)
    output = []
    for i, frame in enumerate(frames):
        transform = np.eye(4);transform[:3, :3] = rotations[i]
        transform[:3, 3] = [np.interp(frame, ids, transforms[:, k, 3]) for k in range(3)]
        k = np.array([np.interp(frame, ids, intrinsics[:, a, b]) for a in range(3) for b in range(3)]).reshape(3, 3)
        output.append(dict(frame_id=int(frame), camera_to_world=transform.tolist(), pixel_K=k.tolist(),
                           image_size=data['original_image_size'], camera_estimation_source='registered_vggt' if frame in ids else 'registered_vggt_interpolated'))
    return dict(frames=output, interpolation='linear translation/intrinsics, shortest-arc rotation; no extrapolation')


def project_world(points, camera_to_world, pixel_K):
    """Project CV (+Z forward) world points; behind-camera points become NaN."""
    p = np.asarray(points, float).reshape(-1, 3)
    t, k = np.asarray(camera_to_world, float), np.asarray(pixel_K, float)
    if t.shape != (4, 4) or k.shape != (3, 3) or not np.isfinite(np.r_[t.ravel(), k.ravel()]).all():
        raise ValueError('Need finite 4x4 CV camera_to_world and 3x3 pixel K')
    camera = (p-t[:3, 3]) @ t[:3, :3]
    homogeneous = camera @ k.T
    result = np.full((len(p), 2), np.nan)
    valid = camera[:, 2] > 1e-8
    result[valid] = homogeneous[valid, :2] / homogeneous[valid, 2, None]
    return result


def source_camera(plan, observation, frame):
    """Use only explicitly supplied camera records; require an exact frame match."""
    context_path = observation/'context.json'
    context = json.loads(context_path.read_text()) if context_path.exists() else {}
    sources = [plan, plan.get('reconstruction', {}), context]
    for owner in sources:
        if not isinstance(owner, dict):
            continue
        for key in ('contact_feedback_camera', 'camera_poses', 'multiview_evidence'):
            value = owner.get(key)
            if value is None:
                continue
            provenance = str(value) if isinstance(value, (str, Path)) else key
            data = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value
            if isinstance(data, dict) and isinstance(data.get('frames'), list):
                rows = data['frames']
                # Reconstruction evidence stores parallel frame/calibration lists.
                if rows and isinstance(rows[0], int):
                    rows = [dict(frame_id=f, camera_to_world=data['camera_to_world'][i],
                                 pixel_K=data['frame_intrinsics'][i], image_size=data['image_size'])
                            for i, f in enumerate(rows)]
            else:
                rows = data if isinstance(data, list) else [data]
            for row in rows:
                if not isinstance(row, dict) or row.get('frame_id', row.get('frame')) != frame:
                    continue
                k = row.get('pixel_K', row.get('K'))
                image_size = row.get('image_size', data.get('image_size') if isinstance(data, dict) else None)
                image_size = image_size or owner.get('camera_image_size')
                if image_size is None and 'width' in row and 'height' in row:
                    image_size = [row['width'], row['height']]
                if row.get('camera_to_world') is None or k is None or image_size is None:
                    continue
                try:
                    size=np.asarray(image_size,float);intrinsic=np.asarray(k,float);transform=np.asarray(row['camera_to_world'],float)
                    if size.shape!=(2,) or not np.isfinite(size).all() or np.any(size<=0):continue
                    project_world([], transform, intrinsic)
                    if intrinsic[0,0]<=0 or intrinsic[1,1]<=0:continue
                    if not np.allclose(transform[3],[0,0,0,1],atol=1e-5):continue
                    if not np.allclose(transform[:3,:3].T@transform[:3,:3],np.eye(3),atol=1e-3) or np.linalg.det(transform[:3,:3])<=0:continue
                except (ValueError,TypeError):
                    continue
                return dict(camera_to_world=row['camera_to_world'], pixel_K=k,
                            image_size=image_size, frame=frame, source=provenance,
                            camera_estimation_source=row.get('camera_estimation_source'))
    return None

