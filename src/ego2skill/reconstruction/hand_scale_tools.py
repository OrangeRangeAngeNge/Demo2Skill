"""Input: global-scale/MANO-pose proposal. Output: reproducible source/SIM/overlay review frames."""
import copy
import os
from pathlib import Path
import subprocess
import numpy as np
from ego2skill.dataset import dump
from .hand_scale import read, scale_scene, scaled


def sample_frames(video, rows, output, count):
    import cv2
    from PIL import Image, ImageDraw
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    selected = [rows[i] for i in np.unique(np.linspace(0, len(rows)-1, min(count, len(rows))).astype(int))]
    cap = cv2.VideoCapture(str(video))
    result = []
    tiles = []
    try:
        for row in selected:
            cap.set(cv2.CAP_PROP_POS_FRAMES, row['frame_id'])
            ok, rgb = cap.read()
            if not ok:
                continue
            path = out/f"{row['frame_id']:06d}.png"
            cv2.imwrite(str(path), rgb)
            tile = Image.fromarray(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
            tile.thumbnail((256, 160))
            canvas = Image.new('RGB', (256, 184), 'white')
            canvas.paste(tile, (0, 24))
            ImageDraw.Draw(canvas).text((6, 5), f"frame {row['frame_id']}", fill='black')
            tiles.append(canvas)
            result.append(dict(frame_id=row['frame_id'], image=str(path)))
    finally:
        cap.release()
    sheet = Image.new('RGB', (256*6, 184*max(1, (len(tiles)+5)//6)), 'white')
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i%6)*256, (i//6)*184))
    sheet.save(out/'contact_sheet.jpg')
    return result


def evaluate(scene, cameras, video, reference, candidate, output, options):
    import cv2
    import mujoco
    from .scene import build
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'candidate.json', candidate)
    rows = {r['frame_id']: scaled(r, candidate['scale']) for r in cameras}
    hands = []
    for frame in candidate['frames']:
        hands += [dict(hand, camera_to_world=rows[frame['frame_id']]['camera_to_world']) for hand in frame['hands']]
    request = out/'mano_input.json'
    dump(request, dict(reference=read(reference), hands=hands))
    worker = str(Path(__file__).with_name('hand_scale_mano.py'))
    mano_python = options.get('mano_python') or os.environ.get('HAWOR_NATIVE_PYTHON') or os.environ.get('HAWOR_PYTHON') or 'python3'
    hawor_root = options.get('hawor_root') or os.environ.get('HAWOR_NATIVE_ROOT') or os.environ.get('HAWOR_ROOT')
    if not hawor_root:
        raise RuntimeError('Set HAWOR_NATIVE_ROOT (or hand_scale.hawor_root) to the HaWoR repository root')
    command = [str(mano_python), worker, str(request), str(out/'mano'), str(hawor_root)]
    with (out/'mano.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    meshes = read(out/'mano/hands.json')
    calibrated = scale_scene(scene, candidate['scale'], out/'meshes')
    dump(out/'general_scene.json', calibrated)  # Initial scene only; never includes review hands/poses.
    evidence = []
    cursor = 0
    cap = cv2.VideoCapture(str(video))
    try:
        for frame in candidate['frames']:
            folder = out/str(frame['frame_id'])
            folder.mkdir(exist_ok=True)
            snapshot = copy.deepcopy(calibrated)
            for body in snapshot['bodies']:
                if body['name'] in frame.get('object_poses', {}):
                    pose = frame['object_poses'][body['name']]
                    body['pos_m'] = (np.array(pose[:3])*candidate['scale']).tolist()
                    body['quat_wxyz'] = pose[3:]
                if body['name'] in frame.get('joints', {}):
                    from .joints import fields
                    value = frame['joints'][body['name']]
                    body['joint'][fields(body['motion'])[1]] = value*(candidate['scale'] if body['motion'] == 'slide' else 1)
            for hand in frame['hands']:
                mesh = meshes[cursor]
                cursor += 1
                geom = dict(type='mesh', mesh_file=mesh['mesh'], pos_m=[0, 0, 0], quat_wxyz=[1, 0, 0, 0],
                            rgba=[.2, .65, .95, 1], mass_kg=.001, friction=[.5, .01, .001])
                snapshot['bodies'].append(dict(name='scale_reference_'+hand['side'], parent=None, motion='fixed',
                    pos_m=[0, 0, 0], quat_wxyz=[1, 0, 0, 0], joint=None, geoms=[geom], visual_meshes=[geom]))
            camera = rows[frame['frame_id']]
            w, h = camera['image_size']
            transform = np.asarray(camera['camera_to_world'])
            k = np.asarray(camera['pixel_K'])
            if abs(k[0, 1]) > 1e-8:
                raise ValueError('Skewed camera unsupported')
            # Reuse scene.build's calibrated camera path instead of overriding OpenGL frusta.
            snapshot['camera'] = dict(
                position_m=transform[:3, 3].tolist(),
                look_at_m=(transform[:3, 3]+transform[:3, 2]).tolist(),
                up=(-transform[:3, 1]).tolist(),
                fovy_deg=float(np.degrees(2*np.arctan(h/(2*k[1, 1])))),
                intrinsics=dict(fx=float(k[0, 0]), fy=float(k[1, 1]), cx=float(k[0, 2]),
                                cy=float(k[1, 2]), width=w, height=h))
            dump(folder/'review_scene.json', snapshot)
            model, data = build(snapshot, folder/'model')
            width = min(w, 900)
            height = round(h*width/w)
            model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(height, model.vis.global_.offheight)
            with mujoco.Renderer(model, height=height, width=width) as renderer:
                renderer.update_scene(data, camera='ego')
                sim = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame['frame_id'])
            ok, source = cap.read()
            if not ok:
                raise ValueError('Cannot decode selected frame')
            source = cv2.resize(source, (width, height))
            overlay = cv2.addWeighted(source, .5, sim, .5, 0)
            panels = []
            for name, image in [('REAL', source), ('SIM + fixed MANO', sim), ('OVERLAY', overlay)]:
                cv2.putText(image, name, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
                panels.append(image)
            path = folder/'comparison.jpg'
            cv2.imwrite(str(path), np.concatenate(panels, axis=1))
            evidence.append(str(path))
    finally:
        cap.release()
    dump(out/'evidence.json', dict(images=evidence, physical_success=False, reference=str(reference)))
    return evidence
