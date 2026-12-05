"""Freeform RGB reconstruction -> scene/camera handoff -> existing Sharpa assets."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
import mujoco
from ego2skill.tools.io import read, write, prepare, file_hash
from ego2skill.dataset import inspect
from .robot_scene import build
from .handoff import workspace, publish, extract_simulation_physics, isolate_model_assets

ROOT = Path(__file__).absolute().parents[3]


def _apply_simulation_physics(xml_path, phys):
    """Apply preserved reconstruction solver <option> onto assembled Sharpa scene XML."""
    if not phys:
        return
    opt_cfg = phys.get('option') or {}
    flag_cfg = phys.get('option_flag') or {}
    if not opt_cfg and not flag_cfg:
        return
    xml_path = Path(xml_path)
    tree = ET.parse(xml_path)
    root = tree.getroot()
    opt = root.find('option')
    if opt is None:
        opt = ET.SubElement(root, 'option')
    for k, v in opt_cfg.items():
        if k == 'iterations':
            existing = int(float(opt.get('iterations', '0')))
            opt.set('iterations', str(max(existing, int(float(v)))))
        else:
            opt.set(str(k), str(v))
    if flag_cfg:
        flag = opt.find('flag')
        if flag is None:
            flag = ET.SubElement(opt, 'flag')
        for k, v in flag_cfg.items():
            flag.set(str(k), str(v))
    tree.write(xml_path, encoding='unicode')
    mujoco.MjModel.from_xml_path(str(xml_path))


def _isolate_reused_assets(assets, dest_inputs):
    """Copy reused asset files into this run's assets/inputs so no path points into an old run."""
    dest_inputs = Path(dest_inputs).resolve()
    dest_inputs.mkdir(parents=True, exist_ok=True)
    isolated = dict(assets)
    for key, fname in (
        ('initial_state', 'initial_state.npz'),
        ('model', 'model.json'),
        ('source_sheet', 'source_sheet.jpg'),
    ):
        src = isolated.get(key)
        if src and Path(src).is_file():
            dst = dest_inputs / fname
            if Path(src).resolve() != dst:
                shutil.copy2(src, dst)
            isolated[key] = str(dst)
    src_scene = Path(isolated['scene']).resolve()
    dst_scene = dest_inputs / 'scene.xml'
    tree = ET.parse(src_scene)
    root = tree.getroot()
    res_dir = dest_inputs / 'resources'
    copied = {}
    for el in root.iter():
        fval = el.get('file')
        if not fval:
            continue
        p = Path(fval)
        if not p.is_absolute():
            p = (src_scene.parent / p).resolve()
        if not p.is_file() or 'third_party' in p.parts:
            continue
        if p not in copied:
            res_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(str(p).encode()).hexdigest()[:10]
            dst = res_dir / f'{digest}_{p.name}'
            if p != dst and not dst.exists():
                shutil.copy2(p, dst)
            copied[p] = str(dst)
        el.set('file', copied[p])
    tree.write(dst_scene, encoding='utf-8', xml_declaration=True)
    isolated['scene'] = str(dst_scene)
    isolated['scene_sha256'] = file_hash(dst_scene)
    isolated['source_scene'] = str(dst_scene)
    isolated.pop('source_initial_qpos', None)
    if isinstance(isolated.get('source_video'), dict) and isolated.get('source_sheet'):
        isolated['source_video'] = dict(isolated['source_video'], path=isolated['source_sheet'])
    if isinstance(isolated.get('resources'), list):
        new_res = []
        for r in isolated['resources']:
            r2 = dict(r)
            rp = Path(r2['path']).resolve() if r2.get('path') else None
            if rp and rp in copied:
                r2['path'] = copied[rp]
                r2['source_reference'] = Path(copied[rp]).name
            elif r2.get('source_reference'):
                r2['source_reference'] = Path(str(r2['source_reference'])).name
            new_res.append(r2)
        isolated['resources'] = new_res
    write(dest_inputs / 'manifest.json', isolated)
    return isolated


def visual(context):
    """Run the standalone freeform visual and mechanism reconstruction stage."""
    config = read(context.options.llm_config)
    options = config.get('reconstruction', {})
    output = context.root / 'reconstruction/freeform'
    cmd = [sys.executable, str(ROOT / 'reconstruction_pipeline/run.py'), '--video', context.video,
           '--output', str(output), '--handoff', '--python', sys.executable,
           '--rounds', str(options.get('rounds', 1)), '--model', options.get('model', 'gpt-5'),
           '--effort', options.get('reasoning_effort', 'high'), '--service-tier', options.get('service_tier', 'default'),
           '--grounding', options.get('grounding', 'vggt'), '--round-timeout', str(options.get('timeout_seconds', 5400))]
    for key in ['codex', 'blender', 'mujoco_python', 'vggt_python', 'vggt_root', 'checkpoint', 'auth_source', 'frames', 'prompt', 'skill_library']:
        if key in options:
            cmd += ['--' + key.replace('_', '-'), str(options[key])]
    if context.options.reuse_reconstruction:
        cmd += ['--reuse-visual', str(workspace(context.options.reuse_reconstruction))]
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / 'freeform.log').open('w') as log:
        subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return output / 'workspace'


def run(context):
    options = context.options
    hand_collision = getattr(options, 'hand_collision', None)
    if options.reuse_assets and hand_collision is not None:
        raise ValueError('--hand-collision requires rebuilding assets; omit --reuse-assets')
    if options.reuse_assets and not options.reuse_reconstruction:
        raise ValueError('--reuse-assets also requires its matching --reuse-reconstruction for scene/camera semantics')
    context.status('reconstruction')
    target = context.root / 'reconstruction'
    source = workspace(options.reuse_reconstruction) if options.reuse_reconstruction else None
    if source and (source == target or source in target.parents):
        raise ValueError('Output must not be inside a reused reconstruction')
    if source and (source / 'general_scene.json').is_file() and not (source / 'camera.json').is_file():
        # Existing general scenes remain readable, but never launch their old authoring runner.
        target.mkdir(parents=True, exist_ok=True)
        model = read(source / 'general_scene.json')
        if not model.get('simulation_physics'):
            for cand in (source / 'freeform/workspace/simulation/scene.xml', source / 'simulation/scene.xml'):
                phys = extract_simulation_physics(cand)
                if phys:
                    model['simulation_physics'] = phys
                    break
        isolate_model_assets(model, target / 'assets')
        write(target / 'general_scene.json', model)
        info = inspect(context.video, target)
        previous = read(source / 'input.json')
        if previous['sha256'] != info['sha256']:
            raise ValueError('Reused reconstruction belongs to another source video')
        from ego2skill.tools.camera import copy_camera_inputs
        copy_camera_inputs(source, target, info['sha256'])
    else:
        if source is None or not all((source / p).is_file() for p in ['general_scene.json', 'camera_track.json']):
            source = context.timings.call('freeform_reconstruction', visual, context)
        context.timings.call('visual_asset_handoff', publish, source, target, context.video)
    # Existing measured-MANO review applies one global metric scale before robot assembly.
    from .hand_scale import run as ground_hand_scale
    context.status('human_hand_scale_grounding')
    context.timings.call('human_hand_scale_grounding', ground_hand_scale, target, context.video, reuse_assets=bool(options.reuse_assets))
    model, info = read(target / 'general_scene.json'), read(target / 'input.json')
    context.status('robot_scene_and_task_selection')
    if options.reuse_assets:
        assets = read(options.reuse_assets)
        if assets.get('source_video_sha256') != file_hash(context.video):
            raise ValueError('Reused robot assets belong to another source video')
        assets = _isolate_reused_assets(assets, context.root / 'assets/inputs')
    else:
        context.timings.call('robot_scene_assembly', build, model, context.root / 'robot',
                             physics_profile='native', hand_collision=hand_collision or 'mesh')
        _apply_simulation_physics(context.root / 'robot/outputs/scene.xml', model.get('simulation_physics'))
        assets = context.timings.call('asset_preparation', prepare, context.video,
                 context.root / 'robot/outputs/scene.xml', context.root / 'assets',
                 initial_qpos=context.root / 'robot/initial_qpos.npy', reconstruction_scene=model)
    if options.initial_state:
        assets['initial_state'] = str(Path(options.initial_state).resolve(strict=True))
    if options.target_object and options.target_object not in {b['name'] for b in model['bodies']}:
        raise ValueError('Unknown target object: ' + options.target_object)
    return dict(model=model, info=info, assets=assets)
