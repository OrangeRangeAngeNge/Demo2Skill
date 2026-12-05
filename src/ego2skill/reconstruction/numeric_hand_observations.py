"""Reuse calibrated HaWoR; repose a frozen MANO identity, fit translation, select stable frames."""
from pathlib import Path
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from ego2skill.tools.io import read,write
from .hand_scale_fit import translate_hand


def collect(scene,rows,video,reference,output,options):
    from ego2skill.tools.observe import track
    cameras=write(output/'input_cameras.json',dict(frames=rows))
    mapping={}
    for support in scene['initial_hand_support']:
        for side in support['hands']:mapping.setdefault(side,[]).append(support['object'])
    selected=[]
    import cv2
    cap=cv2.VideoCapture(str(video));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    max_frame=min(len(rows)-1,round(options.get('static_window_s',.4)*fps))
    for side,objects in sorted(mapping.items()):
        result=track(video,output.parent.parent/'tracking',side,'hawor',camera_poses=cameras)
        folder=Path(result['path']).parent
        native=np.load(folder/'mano_parameters.npz');raw=np.load(folder/'all_hand_meshes.npz')
        detections=read(folder/'detections.json')
        indices={int(fid):i for i,fid in enumerate(native['frame_ids'])}
        first=None;items=[]
        for row in rows[:max_frame+1]:
            fid=row['frame_id']
            if fid not in indices or not raw[side+'_valid'][fid] or not raw[side+'_detected'][fid] or raw[side+'_box_interpolated'][fid]:continue
            nodes=raw[side+'_joints'][fid];k=np.array(row['pixel_K']);q=nodes@k.T;uv=q[:,:2]/q[:,2,None]
            w,h=row['image_size']
            visible=((uv>=3)&(uv<np.array([w,h])-3)).all(1)
            # A detector box may include a cropped forearm: require the PALM anchors instead.
            if not np.isfinite(uv).all() or (nodes[:,2]<=.01).any() or visible.sum()<18 or not visible[[0,5,9,13,17]].all() or detections['scores'][fid]<options.get('min_detection_score',.3):continue
            if first is None:
                if fid>1:break
                first=uv[0]
            if np.linalg.norm(uv[0]-first)>options.get('max_wrist_pixel_motion_fraction',.025)*max(w,h):continue
            n=indices[fid];orient=native['global_orient'][n]
            if side=='left':
                mirror=np.diag([-1,1,1]);orient=Rotation.from_matrix(mirror@Rotation.from_rotvec(orient).as_matrix()@mirror).as_rotvec()
            items.append(dict(frame_id=fid,objects=objects,side=side,camera=row,observed=nodes,visible=visible,
                              hand=dict(side=side,translation_m=[0,0,0],global_orient=orient.tolist(),hand_pose=native['hand_pose'][n].tolist())))
        ids=np.unique(np.linspace(0,len(items)-1,min(len(items),min(12,int(options.get('sample_frames',8))))).round().astype(int)) if items else []
        selected += [items[i] for i in ids]
    if not selected:
        write(output/'selection.json',dict(quality=[],method='programmatic',frames=[],reason='No direct near-static palm observations'))
        return []
    # Fixed shape/scale from reference, native predicted finger rotations; zero translation initially.
    request=write(output/'mano_input.json',dict(reference=read(reference),hands=[dict(r['hand'],camera_to_world=np.eye(4).tolist()) for r in selected]))
    worker=str(Path(__file__).with_name('hand_scale_mano.py'))
    from ego2skill.orchestration.tracking.hawor import runtime
    native,python=runtime()
    command=[options.get('mano_python',python),worker,request,str(output/'fixed_mano'),str(options.get('hawor_root',native))]
    with (output/'mano.log').open('w') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
    meshes=read(output/'fixed_mano/hands.json');good=[];quality=[]
    if len(meshes)!=len(selected):raise ValueError('Incomplete fixed MANO reposing')
    import trimesh
    for r,mesh in zip(selected,meshes):
        local=np.asarray(mesh['joints_world_m'])
        if local.shape!=(21,3):raise ValueError('Expected OpenPose-ordered MANO 21 joints')
        translation,error=translate_hand(local,r['observed'],np.array(r['camera']['pixel_K']),r['visible'])
        limit=options.get('max_model_reprojection_px',.01*max(r['camera']['image_size']))
        quality.append(dict(frame_id=r['frame_id'],side=r['side'],model_reprojection_rms_px=error,limit_px=limit))
        if error>limit:continue
        r['hand']['translation_m']=translation.tolist();r['joints']=local+translation
        r['vertices']=np.asarray(trimesh.load(mesh['mesh'],force='mesh',process=False).vertices)+translation
        good.append(r)
    write(output/'selection.json',dict(quality=quality,method='programmatic_direct_detections_initial_static_window',frames=[dict(frame_id=r['frame_id'],side=r['side'],objects=r['objects'],in_image_nodes=int(r['visible'].sum())) for r in good]))
    return good
