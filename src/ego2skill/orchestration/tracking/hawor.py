"""HaWoR camera-space wrist observations, independent of grasp generation."""
from pathlib import Path
import fcntl,hashlib,json,os,subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from ego2skill.dataset import dump
from ego2skill.tools.io import file_hash


def wrist_from_joints(joints, valid):
    """OpenPose-ordered MANO joints -> anatomical palm frame, not robot axes."""
    joints=np.asarray(joints,float);valid=np.asarray(valid,bool).copy()
    if joints.shape!=(len(valid),21,3):raise ValueError('Expected MANO joints[N,21,3]')
    poses=np.full((len(valid),7),np.nan)
    for i in np.flatnonzero(valid):
        p=joints[i]
        if not np.isfinite(p).all() or p[0,2]<=0:valid[i]=False;continue
        x=p[5]-p[17];y=(p[5]+p[17])/2-p[0]
        if np.linalg.norm(x)<1e-6:valid[i]=False;continue
        x/=np.linalg.norm(x);y-=x*np.dot(x,y)
        if np.linalg.norm(y)<1e-6:valid[i]=False;continue
        y/=np.linalg.norm(y);z=np.cross(x,y)
        q=Rotation.from_matrix(np.column_stack((x,y,z))).as_quat()[[3,0,1,2]]
        poses[i]=np.r_[p[0],q]
    return poses,valid


def prepare_video(video, output, *, focal_px=None, intrinsics=None):
    """Stage source-clock RGB, rectified to the native model's single centered pinhole K."""
    import cv2
    video=Path(video).resolve();out=Path(output).resolve();frames=out/'all_frames'
    frames.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps<=0 or min(width,height)<=0:
        cap.release();raise ValueError('Invalid source video')
    # Without calibrated ego intrinsics use a documented pinhole prior, not
    # MoGe or a reconstructed object's apparent size.
    focal=float(focal_px if focal_px is not None else max(width,height))
    if not np.isfinite(focal) or focal<=0:
        cap.release();raise ValueError('Invalid focal prior')
    n=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:break
            if not cv2.imwrite(str(frames/f'{n:06d}.jpg'),image):raise OSError('Cannot write RGB frame')
            n+=1
    finally:cap.release()
    if n<2:raise ValueError('Video needs at least two frames')
    for old in frames.glob('*.png'):old.unlink()
    for path in frames.glob('*.jpg'):
        if path.stem.isdigit() and int(path.stem)>=n:path.unlink()
    if intrinsics is not None:
        intrinsics = np.array(intrinsics, dtype=float, copy=True)
        if intrinsics.shape != (n,3,3) or not np.isfinite(intrinsics).all() or np.any(intrinsics[:,[0,1],[0,1]] <= 0):
            raise ValueError('Intrinsics must cover every decoded source frame')
        original = intrinsics.copy()
        target = np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1.]])
        target[0,0] = target[1,1] = (intrinsics[0,0,0]+intrinsics[0,1,1])/2
        transforms = []
        for i,k in enumerate(intrinsics):
            # HaWoR accepts one focal. Rectify PIXELS, not the 3-D camera frame.
            equal = target.copy()
            transform = equal @ np.linalg.inv(k); transforms.append(transform.tolist())
            if not np.allclose(transform,np.eye(3),atol=1e-8):
                path=frames/f'{i:06d}.jpg';image=cv2.imread(str(path))
                cv2.imwrite(str(path),cv2.warpPerspective(image,transform,(width,height)))
            intrinsics[i] = equal
        np.save(frames/'original_intrinsics.npy', original)
        dump(out/'rectification.json',dict(original_to_inference_pixels=transforms,camera_frame='unchanged OpenCV XYZ',note='Fixed centered inference K for native HaWoR; source video, camera XYZ and original K remain unchanged'))
        np.save(frames/'intrinsics.npy', intrinsics)
        first = intrinsics[0]
        focal = float((first[0,0]+first[1,1])/2)
    else:
        first = np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1.]])
        (frames/'intrinsics.npy').unlink(missing_ok=True)
        (frames/'original_intrinsics.npy').unlink(missing_ok=True)
        (out/'rectification.json').unlink(missing_ok=True)
    np.save(frames/'000000_intrinsics.npy', first)
    dump(out/'tracking_config.json',dict(video=str(video),video_sha256=file_hash(video),input_backend='rgb_only',focal_px=focal))
    dump(out/'input_report.json',dict(frames=n,fps=fps,width=width,height=height,segmentation=False,depth=False,object_tracking=False,focal_px=focal,intrinsics_source='source_camera_track_rectified' if intrinsics is not None else ('provided' if focal_px is not None else 'max_image_dimension_prior'),metric_scale_is_estimated=True))
    return out


def runtime():
    base=Path(__file__).resolve().parents[5]/'.cache/hawor-native'
    return (Path(os.environ.get('HAWOR_NATIVE_ROOT',base/'HaWoR')).resolve(),
            os.environ.get('HAWOR_NATIVE_PYTHON',str(base/'.venv/bin/python')))


def run(tracking, output, *, side):
    """One native bimanual run; source-clock camera outputs shared by both hands."""
    if side not in ('left','right'):raise ValueError('side must be left or right')
    tracking=Path(tracking).resolve();out=Path(output).resolve();root=out.parent
    root.mkdir(parents=True,exist_ok=True)
    native,python=runtime()
    worker=Path(__file__).with_name('hawor_inference.py')
    cfg=json.loads((tracking/'tracking_config.json').read_text())
    code=hashlib.sha256(worker.read_bytes()+Path(__file__).read_bytes())
    for source in sorted(native.rglob('*.py')):code.update(source.read_bytes())
    key=dict(version=4,implementation='native_bimanual_infiller',video_sha256=file_hash(cfg['video']),
             input=str(tracking),config=cfg,code_sha256=code.hexdigest(),native_root=str(native))
    for name in ('original_intrinsics.npy','intrinsics.npy','000000_intrinsics.npy'):
        path=tracking/'all_frames'/name
        if path.exists():key[name]=file_hash(path)
    for name in ('hawor/checkpoints/hawor.ckpt','hawor/checkpoints/infiller.pt','external/detector.pt'):
        path=native/'weights'/name
        stat=path.stat();key[name]=[str(path.resolve()),stat.st_size,stat.st_mtime_ns]
    config=native/'weights/hawor/model_config.yaml'
    if config.exists():key['model_config_sha256']=file_hash(config)
    for hand_side in ('RIGHT','LEFT'):
        asset=native/('_DATA/data/mano/MANO_RIGHT.pkl' if hand_side=='RIGHT' else '_DATA/data_left/mano_left/MANO_LEFT.pkl')
        if asset.exists():
            stat=asset.stat();key[hand_side+'_MANO']=[str(asset.resolve()),stat.st_size,stat.st_mtime_ns]
    key['python']=python
    marker=root/'native_cache.json'
    with (root/'.native.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        required=('wrist_track.npz','all_hand_meshes.npz','mano_parameters.npz','detections.json','reconstruction_timing.json')
        cached=marker.exists() and json.loads(marker.read_text())==key and all((root/s/f).is_file() for s in ('left','right') for f in required)
        if not cached:
            env=dict(os.environ,PYTORCH_JIT='0',PYOPENGL_PLATFORM='egl',MPLBACKEND='Agg',
                     TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',HF_HUB_OFFLINE='1',WANDB_MODE='disabled',
                     NO_ALBUMENTATIONS_UPDATE='1',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
            for name,folder in [('HOME','home'),('XDG_CONFIG_HOME','config'),('XDG_CACHE_HOME','cache'),
                                ('XDG_DATA_HOME','data'),('TMPDIR','tmp'),('YOLO_CONFIG_DIR','yolo'),('MPLCONFIGDIR','mpl')]:
                target=root/'runtime'/folder;target.mkdir(parents=True,exist_ok=True);env[name]=str(target)
            env['PYTHONPATH']=os.pathsep.join([str(native),str(worker.parents[3]),env.get('PYTHONPATH','')])
            with (root/'inference.log').open('w') as log:
                subprocess.run([python,str(worker),'--input',str(tracking),'--output',str(root),'--native-root',str(native)],
                               cwd=native,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=3600)
            dump(marker,key)
    selected=dict(path=str(out/'wrist_track.npz'),backend='hawor',side=side,coordinate_frame='camera',
                  camera_compensation=False,report=str(out/'reconstruction_timing.json'))
    dump(out/'selected_track.json',selected)
    return selected
