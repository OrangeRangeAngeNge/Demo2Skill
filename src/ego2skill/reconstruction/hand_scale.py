"""Fixed-MANO, numerical global-scale grounding. No agent selection, fitting or review."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from ego2skill.dataset import dump

def read(path):
    return json.loads(Path(path).read_text())

def scaled(value, factor):
    """Scale SI geometry/camera translations, never angles, intrinsics, masses or spring constants."""
    lengths = {'pos_m', 'size_m', 'position_m', 'look_at_m', 'point_local_m', 'anchor_m',
               'extent_m', 'convex_surface_error_m', 'range_m', 'initial_m', 'spring_reference_m'}
    if isinstance(value, list):
        return [scaled(v, factor) for v in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in lengths:
            result[key] = (np.asarray(item)*factor).tolist()
        elif key == 'volume_m3':
            result[key] = item*factor**3
        elif key in ('camera_to_world', 'world_to_camera'):
            matrix = np.array(item, float)
            matrix[..., :3, 3] *= factor
            result[key] = matrix.tolist()
        else:
            result[key] = scaled(item, factor)
    return result

def scale_scene(scene, factor, output):
    """Input: immutable general_scene; output: scaled copy with private meshes (UVs preserved)."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError('Scale must be finite and positive')
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    result = scaled(scene, factor)
    copied = {}
    for body in result['bodies']:
        for geom in body['geoms'] + body.get('visual_meshes', []):
            for key in ('mesh_file', 'blender_mesh'):
                if key not in geom:
                    continue
                source = Path(geom[key]).resolve()
                if source not in copied:
                    dest = out / (hashlib.sha256(str(source).encode()).hexdigest()[:12]+source.suffix)
                    if source.suffix.lower() == '.obj':
                        lines = []
                        for line in source.read_text().splitlines():
                            fields = line.split()
                            if fields and fields[0] == 'v':
                                fields[1:4] = [str(float(x)*factor) for x in fields[1:4]]
                                line = ' '.join(fields)
                            lines.append(line)
                        dest.write_text('\n'.join(lines)+'\n')
                    else:
                        import trimesh
                        mesh = trimesh.load(source, force='mesh', process=False)
                        mesh.apply_scale(factor)
                        mesh.export(dest)
                    copied[source] = str(dest)
                geom[key] = copied[source]
    return result

def camera_track(root, info):
    """Read only source-video-matched calibrated cameras; never substitute a static camera."""
    published = root/'camera_inputs.json'
    if published.exists():
        record = read(published)
        if record.get('video_sha256') != info['sha256']:
            raise ValueError('Camera/video identity mismatch')
        path = record.get('inputs', {}).get('camera_poses')
        if path:
            raw = read(path)
            rows = raw['frames'] if isinstance(raw, dict) else raw
            return [dict(r, frame_id=r.get('frame_id', r.get('frame'))) for r in rows]
    path = root/'modeling/registration/cameras.json'
    manifest = root/'vggt_manifest.json'
    if path.exists() and manifest.exists() and read(manifest).get('video_sha256') == info['sha256']:
        raw = read(path)
        return [dict(frame_id=r['frame'], camera_to_world=r['camera_to_world'],
                     pixel_K=r['intrinsics_original'], image_size=raw['original_image_size']) for r in raw['frames']]
    return []

def validate_candidate(candidate, rows, scene, bounds):
    factor = float(candidate['scale'])
    if not np.isfinite(factor) or not bounds[0] <= factor <= bounds[1]:
        raise ValueError('Global scale outside configured bounds')
    known = {b['name']: b for b in scene['bodies']}
    available = {r['frame_id'] for r in rows}
    frames = candidate['frames']
    if len({r['frame_id'] for r in frames}) < 2:
        raise ValueError('Need at least two distinct calibrated interaction frames')
    if len(frames) > 12:
        raise ValueError('At most 12 review frames')
    for frame in frames:
        if frame['frame_id'] not in available or not frame['objects'] or not frame['hands']:
            raise ValueError('Unknown frame or missing interaction')
        if set(frame['objects'])-known.keys():
            raise ValueError('Unknown interaction object')
        for name, pose in frame.get('object_poses', {}).items():
            if name not in known or known[name]['parent'] is not None or len(pose) != 7 or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
                raise ValueError('Expected finite root object pose')
        for name, value in frame.get('joints', {}).items():
            if name not in known or known[name]['motion'] not in ('hinge', 'slide') or not np.isfinite(value):
                raise ValueError('Unknown articulated joint')
            from .joints import fields
            lo, hi = known[name]['joint'][fields(known[name]['motion'])[0]]
            if not lo <= value <= hi:
                raise ValueError('Review joint outside original limits')
        if len(frame['hands']) > 2 or len({h['side'] for h in frame['hands']}) != len(frame['hands']):
            raise ValueError('At most one hand per side')
        for hand in frame['hands']:
            if set(hand)-{'side', 'translation_m', 'global_orient', 'hand_pose'}:
                raise ValueError('Hand identity/scale is frozen')
            if hand['side'] not in ('left', 'right'):
                raise ValueError('Unknown hand side')
            for key, length in [('translation_m', 3), ('global_orient', 3), ('hand_pose', 45)]:
                if np.asarray(hand[key]).shape != (length,) or not np.isfinite(hand[key]).all():
                    raise ValueError('Invalid MANO pose: '+key)
            if hand['translation_m'][2] <= 0:
                raise ValueError('Hand must be in front of camera')
    return candidate

def publish(root, result):
    """Input: accepted result journal. Output: restored published files; safe to repeat."""
    dump(root/'general_scene.json', read(result['scene']))
    dump(root/'camera_inputs.json', read(result['cameras']))
    shutil.copy2(root/'hand_scale/calibrated_model/scene.xml', root/'scene.xml')
    return result

def accept(root, rows, reference, candidate, trial, identity, info):
    """Input: jointly accepted proposal. Output: backed-up originals and published metric scene."""
    from .scene import build
    output = root/'hand_scale'
    # Evaluation already produced the scaled initial scene, before review-only object/hand poses.
    calibrated = read(trial/'general_scene.json')
    calibrated['hand_scale_grounding'] = dict(
        scale=candidate['scale'], reference=str(reference),
        confidence='approximate human-size prior', review=str(trial/'review.json'))
    dump(output/'general_scene.json', calibrated)
    dump(output/'camera_poses.json', dict(frames=scaled(rows, candidate['scale'])))
    dump(output/'camera_inputs.json', dict(video_sha256=info['sha256'], inputs=dict(
        camera_poses=str(output/'camera_poses.json'), camera_image_size=rows[0]['image_size'])))
    transform = root/'modeling/registration/world_transform.json'
    if transform.exists():
        world = read(transform)
        world['scale'] *= candidate['scale']
        world['translation'] = (np.asarray(world['translation'])*candidate['scale']).tolist()
        world['scale_status'] = 'hand-grounded approximate prior'
        dump(output/'world_transform.json', world)
    build(calibrated, output/'calibrated_model')
    for name in ('general_scene.json', 'camera_inputs.json', 'scene.xml'):
        source = root/name
        backup = output/('original_'+name)
        if source.exists() and not backup.exists():
            shutil.copy2(source, backup)
    result = dict(status='applied', identity=identity, scale=candidate['scale'],
                  scene=str(output/'general_scene.json'), cameras=str(output/'camera_inputs.json'),
                  review=str(trial/'review.json'),
                  mass_policy='preserved masses/friction/spring constants; inertia rebuilt from resized geometry')
    dump(output/'result.json', result)  # Journal first: interrupted publication resumes here.
    return publish(root, result)


def run(root, video, *, reuse_assets=False):
    """Fit fixed-prior MANO support over an initial near-static window; never ask an agent."""
    from ego2skill.llm import configuration
    root=Path(root).resolve();output=root/'hand_scale';output.mkdir(exist_ok=True)
    opts=configuration().get('hand_scale',{})
    scene,info=read(root/'general_scene.json'),read(root/'input.json')
    prior=read(output/'result.json') if (output/'result.json').exists() else {}
    if scene.get('hand_scale_grounding'):
        return publish(root,prior) if prior.get('status')=='applied' else dict(status='skipped',reason='Already calibrated',scale=1.)
    def finish(status,reason,**data):
        result=dict(status=status,reason=reason,method='fixed_mano_numeric_contact',scale=1.,agent_calls=0,**data)
        dump(output/'result.json',result);return result
    if reuse_assets or not opts.get('enabled',True):
        return finish('skipped','Reused compiled assets or calibration disabled')
    default_ref = Path(os.environ.get('DEMO2SKILL_ASSETS_DIR', Path(__file__).resolve().parents[3])) / 'assets/human_hand_reference.json'
    reference = Path(opts.get('reference') or default_ref).resolve()
    if not reference.is_file():return finish('unverified','Missing fixed MANO size prior')
    rows=camera_track(root,info)
    if [r['frame_id'] for r in rows]!=list(range(info['frames'])):
        return finish('unverified','Need complete source-video-matched cameras')
    supports=scene.get('initial_hand_support',[])
    if not supports:return finish('unverified','No explicit initial hand/object support; moving-object tracking is required for later contacts')
    from .numeric_hand_observations import collect
    try:
        records=collect(scene,rows,video,reference,output,opts)
    except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as exc:
        return finish('unverified','Hand observations unavailable: '+str(exc))
    if len({r['frame_id'] for r in records})<3:return finish('unverified','Fewer than three direct, clear, near-static support observations')
    from .hand_scale_fit import SurfaceQuery,fit_scale
    query=SurfaceQuery(scene,records,output/'distance_model')
    train_frames=set(sorted({r['frame_id'] for r in records})[::2])
    train_indices=[i for i,r in enumerate(records) if r['frame_id'] in train_frames]
    fit=fit_scale(query,len(records),opts.get('scale_bounds',[.25,4]),opts.get('max_relative_mad',.15),opts.get('max_interval_ratio',1.5),train_indices=train_indices)
    # Check the FULL fixed MANO surface, not just fingertip centerline proximity.
    penetration=[]
    for i,r in enumerate(records):
        vertices=r['vertices']
        penetration.append(float(max(0,-query.distances(fit['scale'],i,vertices,.0002).min())))
    fit.update(frame_ids=[r['frame_id'] for r in records],max_sampled_hand_penetration_m=max(penetration),
               surface_samples='All fixed MANO vertices per observation; not exhaustive triangle intersection proof',
               image_constraint='HaWoR-implied joints, not independent measured RGB landmarks',
               assumption='Object retains source-frame-zero pose during initial near-static window',
               interval_semantics='Low-cost sensitivity interval, NOT statistical confidence or measured absolute scale')
    fit['passed']=bool(fit['passed'] and max(penetration)<=opts.get('max_penetration_m',.003))
    dump(output/'fit.json',fit)
    frames=[]
    for r in records:
        frames.append(dict(frame_id=r['frame_id'],objects=r['objects'],hands=[r['hand']]))
    # At most one hand per frame in the simple review contract; merge bilateral observations.
    merged={}
    for f in frames:
        d=merged.setdefault(f['frame_id'],dict(frame_id=f['frame_id'],objects=[],hands=[]))
        d['objects']=sorted(set(d['objects']+f['objects']));d['hands']+=f['hands']
    candidate=dict(status='candidate',scale=fit['scale'],reason='Fixed-MANO numeric contact fit',frames=list(merged.values()))
    from .hand_scale_tools import evaluate
    trial=output/'numeric_review'
    evaluate(scene,rows,video,reference,candidate,trial,opts)
    dump(trial/'review.json',dict(verdict='pass' if fit['passed'] else 'unverified',method='numeric_geometry_checks_only',fit=str(output/'fit.json'),visual_acceptance='unverified',physical_success=False))
    if not fit['passed']:return finish('unverified','Contact, scale stability, sensitivity or penetration check failed',candidate_scale=fit['scale'],fit=str(output/'fit.json'))
    identity=hashlib.sha256((json.dumps(scene,sort_keys=True)+reference.read_text()+info['sha256']+json.dumps(rows,sort_keys=True)+json.dumps(opts,sort_keys=True)).encode()).hexdigest()
    result=accept(root,rows,reference,candidate,trial,identity,info)
    result.update(method='fixed_mano_numeric_contact',fit=str(output/'fit.json'),agent_calls=0,confidence='Approximate fixed-hand-size/model-based prior; no independent RGB keypoint validation')
    dump(output/'result.json',result)
    return result
