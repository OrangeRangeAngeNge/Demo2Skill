"""Input: video or scene state. Output: frame evidence, geometry views and isolated hand tracks."""
from pathlib import Path
import cv2
import numpy as np

from ego2skill.common.runtime.kinematics import query as geometry
from .io import scene, write


def view_size(model, width, height):
    scale = min(1., model.vis.global_.offwidth/width, model.vis.global_.offheight/height)
    return max(2, int(width*scale)//2*2), max(2, int(height*scale)//2*2)


def intrinsics(model, camera, width, height):
    import numpy as np
    sensor = model.cam_sensorsize[camera]
    if np.all(sensor > 0):
        fx, fy, px, py = model.cam_intrinsic[camera]
        return fx/sensor[0]*width, fy/sensor[1]*height, width/2-px/sensor[0]*width, height/2-py/sensor[1]*height
    focal = .5*height/np.tan(np.deg2rad(model.cam_fovy[camera])/2)
    return focal, focal, width/2, height/2


def inspect(context, output):
    return write(output, scene(context).describe())


def track(video, output, side, backend='hawor', camera_poses=None):
    """Input: RGB + backend. Output: camera wrist and 21-node tracks on the source clock."""
    from ego2skill.orchestration.tracking import hawor
    from .io import read
    if backend != 'hawor':
        raise ValueError('Hand tracker must be hawor')
    out = Path(output)/backend
    kwargs = {}
    if camera_poses:
        data = read(camera_poses); rows = data['frames'] if isinstance(data, dict) else data
        if [r['frame_id'] for r in rows] != list(range(len(rows))):
            raise ValueError('HaWoR intrinsics must preserve the complete source clock')
        kwargs['intrinsics'] = np.asarray([r['pixel_K'] for r in rows], float)
    result = hawor.run(hawor.prepare_video(upright_video(video, out/'input'), out/'input', **kwargs), out/side, side=side)
    provenance={}
    with np.load(out/side/'all_hand_meshes.npz') as data:
        nodes, presence = data[side+'_joints'], data[side+'_valid']
        provenance={key:data[side+'_'+key] for key in ('detected','direct','infilled') if side+'_'+key in data}
        if 'infilled' in provenance:provenance.update(native_infiller=True,estimator='hawor')
    with np.load(result['path']) as wrist:
        full = out/side/'hand_track.npz'
        np.savez_compressed(full, time=wrist['time'], nodes_camera=nodes, presence=presence, coordinate_frame='camera', **provenance)
    return dict(result, hand_track=str(full.resolve()))


def upright_video(video, output):
    """Input: display-rotated video. Output: identical frame clock with baked orientation."""
    from .io import file_hash, read
    cap = cv2.VideoCapture(str(video))
    try:
        angle = cap.get(cv2.CAP_PROP_ORIENTATION_META)
        if angle == 0:
            return str(video)
        out = Path(output); out.mkdir(parents=True, exist_ok=True)
        record = out/'orientation.json'; target = out/'upright.mp4'
        identity = dict(source=str(Path(video).resolve()), source_sha256=file_hash(video), rotation_degrees=angle)
        if record.exists():
            saved = read(record)
            if any(saved.get(k) != v for k, v in identity.items()) or not target.is_file():
                raise ValueError('Orientation cache belongs to another video or is incomplete')
            return str(target)
        fps = cap.get(cv2.CAP_PROP_FPS); expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
        if not ok: raise ValueError('Cannot decode rotated source')
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened(): raise RuntimeError('Cannot encode upright tracker input')
        count = 0
        try:
            while ok:
                writer.write(frame); count += 1; ok, frame = cap.read()
        finally:
            writer.release()
        if count != expected: raise ValueError('Orientation normalization lost source frames')
        write(record, dict(identity, frames=count, fps=fps, width=width, height=height,
                           video=str(target.resolve()), note='Display orientation baked; no temporal resampling'))
        return str(target)
    finally:
        cap.release()


def render(context, output, hands=None, **camera):
    s = scene(context)
    for side, hand in (hands or {}).items():
        s.pose(side, hand['pose'][:3], hand['pose'][3:], hand['joints'])
    return s.render(output, **camera)


def camera_view(context, output, hands=None, nodes=None, camera='ego'):
    """Same-camera rendering and optional projected 21-node overlay."""
    import cv2
    import mujoco
    import numpy as np
    s = scene(context)
    for side, hand in (hands or {}).items():
        s.pose(side, hand['pose'][:3], hand['pose'][3:], hand['joints'])
    c = s.m.camera(camera).id
    width, height = view_size(s.m, context['width'], context['height'])
    with mujoco.Renderer(s.m, width=width, height=height) as renderer:
        renderer.update_scene(s.d, camera=camera)
        frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    if nodes is not None:
        local = (np.asarray(nodes)-s.d.cam_xpos[c]) @ s.d.cam_xmat[c].reshape(3, 3)
        fx, fy, cx, cy = intrinsics(s.m, c, width, height)
        for i, (x, y, z) in enumerate(local):
            if z < -1e-6:
                u, v = int(cx-fx*x/z), int(cy+fy*y/z)
                cv2.circle(frame, (u, v), 3, (0, 255, 0), -1)
                cv2.putText(frame, str(i), (u+3, v), cv2.FONT_HERSHEY_SIMPLEX, .3, (0, 255, 0))
    from pathlib import Path
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise OSError(path)
    return str(path.resolve())


def pick(context, pixel, camera='ego'):
    """Ray-pick a visible scene surface using pixels from camera_view."""
    import mujoco
    import numpy as np
    s = scene(context); c = s.m.camera(camera).id
    width, height = view_size(s.m, context['width'], context['height'])
    u, v = pixel
    if not 0 <= u < width or not 0 <= v < height:
        raise ValueError('Pixel outside rendered view')
    fx, fy, cx, cy = intrinsics(s.m, c, width, height)
    direction = s.d.cam_xmat[c].reshape(3, 3) @ np.array([(u-cx)/fx, -(v-cy)/fy, -1.])
    direction /= np.linalg.norm(direction); geom = np.array([-1], dtype=np.int32)
    distance = mujoco.mj_ray(s.m, s.d, s.d.cam_xpos[c], direction, None, 1, -1, geom)
    if distance < 0:
        return dict(hit=False)
    point = s.d.cam_xpos[c]+distance*direction; body = int(s.m.geom_bodyid[geom[0]])
    return dict(hit=True, geom=s.m.geom(geom[0]).name, body=s.m.body(body).name,
                world=point.tolist(), local=((point-s.d.xpos[body]) @ s.d.xmat[body].reshape(3, 3)).tolist())



def source_frame(video, time, output, bbox=None):
    """Extract a frame; optional bbox is normalized [left, top, right, bottom]."""
    video, output = Path(video), Path(output)
    cap = cv2.VideoCapture(str(video))
    try:
        fps, count = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count <= 0:
            raise ValueError(f'Cannot decode video {video}')
        if not np.isfinite(time) or time < 0 or time > count / fps:
            raise ValueError(f'Time {time} outside video duration {count/fps}')
        index = min(count - 1, int(round(float(time) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok: raise OSError(f'Cannot read frame {index} of {video}')
        if bbox is not None:
            if len(bbox) != 4: raise ValueError('bbox needs left, top, right, bottom')
            box = np.asarray(bbox, dtype=float)
            if not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError('bbox must be normalized [left, top, right, bottom] within [0, 1]')
            h,w = frame.shape[:2]
            x0, y0 = int(np.floor(box[0]*w)), int(np.floor(box[1]*h))
            x1, y1 = int(np.ceil(box[2]*w)), int(np.ceil(box[3]*h))
            frame = frame[y0:y1,x0:x1]
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), frame): raise OSError(f'Cannot write {output}')
        return dict(path=str(output.resolve()), frame=index, time=index/fps,
            bbox=bbox, source=str(video.resolve()))
    finally:
        cap.release()


def contact_sheet(video, output, count=16):
    cap = cv2.VideoCapture(str(video))
    try:
        fps, total = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0 or total <= 0 or width <= 0 or height <= 0:
            raise ValueError(f'Cannot decode video {video}')
        indices = np.linspace(0, total-1, count).round().astype(int)
        tw = 400; th = max(1, round(height * tw / width)); label = 28
        columns = 4; rows = (count + columns - 1) // columns
        sheet = np.full((rows*(th+label), columns*tw, 3), 245, dtype=np.uint8)
        for i, index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok: raise OSError(f'Cannot read frame {index}')
            y,x = (i//columns)*(th+label), (i%columns)*tw
            sheet[y:y+th,x:x+tw] = cv2.resize(frame,(tw,th))
            cv2.putText(sheet, f'{index/fps:.3f}s  frame {index}', (x+7,y+th+20),
                cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,20),1,cv2.LINE_AA)
        output = Path(output); output.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(output),sheet): raise OSError(f'Cannot write {output}')
        return dict(path=str(output.resolve()), fps=fps, frame_count=total,
            duration_s=total/fps, width=width, height=height, sampled_frames=indices.tolist())
    finally:
        cap.release()

