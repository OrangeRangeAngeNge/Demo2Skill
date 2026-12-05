"""Input: JSON/video/scene paths. Output: validated data, hashes and immutable scene assets."""
import hashlib
import xml.etree.ElementTree as ET
import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda x: x.tolist() if isinstance(x, np.ndarray) else str(x)) + '\n')
    return str(path.resolve())


def array(value, shape, label):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f'{label}: expected finite array {shape}')
    return value


def pose(value):
    value = array(value, (7,), 'pose')
    if not np.isclose(np.linalg.norm(value[3:]), 1, atol=1e-5):
        raise ValueError('Pose quaternion must be unit wxyz')
    return value


def scene(context):
    from ego2skill.tools.geometry import Scene
    return Scene(context['scene'], context['initial_state'])



def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve_file(reference, source_scene, resource_dir=''):
    raw = Path(reference)
    if raw.is_absolute():
        if not raw.is_file(): raise FileNotFoundError(raw)
        return raw.resolve()
    candidates = []
    # Reconstructed XMLs often preserve paths relative to the project directory.
    # Resolve them deterministically without consulting prior trajectories.
    for base in source_scene.parents:
        for rel in (Path(resource_dir) / raw, raw):
            candidate = (base / rel).resolve()
            if candidate.is_file() and candidate not in candidates:
                candidates.append(candidate)
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(f'Cannot resolve scene resource {reference!r} from {source_scene}')
    if len(candidates) > 1 and len({file_hash(p) for p in candidates}) > 1:
        raise ValueError(f'Ambiguous scene resource {reference!r}: {candidates}')
    return candidates[0]


def _structure(element):
    return element.tag, tuple(sorted(element.attrib.items())), tuple(_structure(c) for c in element)


def prepare(video, source_scene, output_dir, *, initial_qpos=None, reconstruction_scene=None):
    """Input: source video/XML. Output: prepared assets; only resource paths change in the XML."""
    import mujoco
    from .geometry import Scene
    from .observe import contact_sheet
    video, source_scene, output_dir = Path(video).resolve(), Path(source_scene).resolve(), Path(output_dir).resolve()
    if not video.is_file(): raise FileNotFoundError(video)
    if not source_scene.is_file(): raise FileNotFoundError(source_scene)
    inputs = output_dir / 'inputs'
    if (inputs/'manifest.json').exists():
        raise FileExistsError(f'Prepared input already exists: {inputs}')
    inputs.mkdir(parents=True,exist_ok=True)
    tree = ET.parse(source_scene)
    root = tree.getroot()
    if root.findall('.//include'):
        raise ValueError('Prepare requires an expanded MJCF scene; included XML must be expanded upstream')
    compiler = root.find('compiler')
    compiler_attrs = {} if compiler is None else compiler.attrib
    before = _structure(root)
    changes, resources = [], []
    for element in root.iter():
        if 'file' not in element.attrib: continue
        resource_dir = compiler_attrs.get('meshdir' if element.tag == 'mesh' else 'texturedir', '')
        original = element.get('file')
        path = _resolve_file(original,source_scene,resource_dir)
        resources.append(dict(kind=element.tag, name=element.get('name'), source_reference=original,
            path=str(path), sha256=file_hash(path), size_bytes=path.stat().st_size))
        element.set('file',str(path)); changes.append((element,original))
    scene_path = inputs/'scene.xml'
    tree.write(scene_path,encoding='utf-8',xml_declaration=True)
    for element, original in changes: element.set('file',original)
    if _structure(root) != before:
        raise RuntimeError('Scene changed beyond resource path resolution')
    scene = Scene(scene_path)
    if initial_qpos is not None:
        qpos = np.load(initial_qpos, allow_pickle=False)
        if qpos.shape != scene.d.qpos.shape or not np.isfinite(qpos).all():
            raise ValueError('Prepared scene initial_qpos does not match model')
        scene.d.qpos[:] = qpos
        mujoco.mj_forward(scene.m, scene.d)
    scene.park()
    nsteps = round(.5/float(scene.m.opt.timestep))
    # Input: reconstructed support metadata. Output: initial state with held poses intact.
    from ego2skill.reconstruction.hand_support import PassiveStep
    passive = PassiveStep(scene.m, scene.d, reconstruction_scene or {'bodies': []})
    if passive.names:
        for _ in range(nsteps): passive(scene.m, scene.d)
    else:
        mujoco.mj_step(scene.m,scene.d,nstep=nsteps)
    mujoco.mj_forward(scene.m,scene.d)
    if not np.isfinite(scene.d.qpos).all() or not np.isfinite(scene.d.qvel).all():
        raise RuntimeError('Scene became nonfinite during settling')
    from .state import snapshot
    state = snapshot(scene.m, scene.d)
    np.savez_compressed(inputs/'initial_state.npz',**state)
    dump(inputs/'model.json',scene.describe())
    sheet = contact_sheet(video,inputs/'source_sheet.jpg')
    manifest = dict(schema_version=1, video=str(video), source_scene=str(source_scene),
        source_video_sha256=file_hash(video), source_scene_sha256=file_hash(source_scene),
        scene=str(scene_path), initial_state=str(inputs/'initial_state.npz'), model=str(inputs/'model.json'),
        source_sheet=str(inputs/'source_sheet.jpg'), source_video=sheet,
        scene_sha256=file_hash(scene_path), initial_state_sha256=file_hash(inputs/'initial_state.npz'),
        resources=resources, changes='Only external resource file paths resolved to absolute paths',
        rgb_only=True, settle_steps=nsteps, settle_duration_s=float(scene.d.time),
        deferred_hand_support=sorted(passive.names),
        source_initial_qpos=str(Path(initial_qpos).resolve()) if initial_qpos is not None else None,
        initial_state_fields=list(state), mujoco_version=mujoco.__version__)
    dump(inputs/'manifest.json',manifest)
    return manifest

