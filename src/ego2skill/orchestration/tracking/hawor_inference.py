"""Native detection/tracking -> temporal MANO -> bimanual infiller; camera coordinates."""
from pathlib import Path
import argparse,inspect,json,os,shutil,sys,time
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--native-root',required=True)
    options=parser.parse_args();source=Path(options.input);out=Path(options.output)
    native=Path(options.native_root);sys.path[0]=str(native);os.chdir(native)
    if not hasattr(inspect,'getargspec'):inspect.getargspec=inspect.getfullargspec
    for name,value in dict(bool=bool,int=int,float=float,complex=complex,object=object,str=str,unicode=str).items():
        if name not in np.__dict__:setattr(np,name,value)
    from lightning_utilities.core.imports import RequirementCache
    original=RequirementCache.__bool__
    RequirementCache.__bool__=lambda self: False if str(getattr(self,'requirement','')).startswith('transformers') else original(self)
    import torch
    from scipy.spatial.transform import Rotation
    from scripts.scripts_test_video.detect_track_video import detect_track_video
    from scripts.scripts_test_video.hawor_video import hawor_motion_estimation,hawor_infiller
    from hawor.utils.process import run_mano,run_mano_left
    from ego2skill.orchestration.tracking.hawor import wrist_from_joints
    cfg=json.loads((source/'tracking_config.json').read_text());info=json.loads((source/'input_report.json').read_text())
    n,fps=info['frames'],info['fps'];started=time.monotonic()
    work=out/'native'
    if work.exists():shutil.rmtree(work)
    (work/'input').mkdir(parents=True)
    (work/'input.mp4').symlink_to(cfg['video'])
    (work/'input/extracted_images').symlink_to(source/'all_frames',target_is_directory=True)
    args=argparse.Namespace(video_path=str(work/'input.mp4'),img_focal=cfg['focal_px'],input_type='file',
                            checkpoint=str(native/'weights/hawor/checkpoints/hawor.ckpt'),
                            infiller_weight=str(native/'weights/hawor/checkpoints/infiller.pt'),static_camera=True)
    start,end,seq,files=detect_track_video(args)
    if len(files)!=n:raise ValueError('Native detector lost source frames')
    chunks,focal=hawor_motion_estimation(args,start,end,seq)
    direct=np.zeros((2,n),bool)
    for side,segments in chunks.items():
        for segment in segments:direct[int(side),np.asarray(segment,int)]=True
    # Keep native pre-infiller parameters for numeric MANO scaling, never use filled frames as observations.
    parameters={}
    for i in range(2):
        root=np.full((n,3),np.nan);pose=np.full((n,45),np.nan);shape=np.full((n,10),np.nan)
        for segment in chunks[i]:
            d=json.loads((Path(seq)/f'cam_space/{i}/{segment[0]}_{segment[-1]}.json').read_text())
            root[segment]=Rotation.from_matrix(np.asarray(d['init_root_orient']).reshape(-1,3,3)).as_rotvec()
            pose[segment]=Rotation.from_matrix(np.asarray(d['init_hand_pose']).reshape(-1,3,3)).as_rotvec().reshape(-1,45)
            shape[segment]=np.asarray(d['init_betas']).reshape(-1,10)
        if i==0:  # Numeric grounding uses the right-MANO-before-reflection convention.
            root[:,1:]*=-1;pose.reshape(n,15,3)[:,:,1:]*=-1
        parameters[i]=(root,pose,shape)
    trans,rot,pose,betas,native_valid=hawor_infiller(args,start,end,chunks)
    finite=np.ones((2,n),bool)
    for value in (trans,rot,pose,betas):finite &= np.isfinite(value.numpy()).all(-1)
    valid=np.asarray(native_valid,bool)&finite&direct.any(axis=1)[:,None]
    tracks=np.load(Path(seq)/f'tracks_{start}_{end}/model_tracks.npy',allow_pickle=True).item()
    detected=np.zeros((2,n),bool);scores=np.zeros((2,n));boxes=np.zeros((2,n,4))
    for track in tracks.values():
        rows=[r for r in track if r['det']]
        if not rows:continue
        side=int(np.mean([float(np.asarray(r['det_handedness']).reshape(-1)[0]) for r in rows])>=.5)
        for row in rows:
            fid=int(row['frame']);box=np.asarray(row['det_box']).reshape(-1)
            if box[4]>=scores[side,fid]:
                detected[side,fid]=True;scores[side,fid]=box[4];boxes[side,fid]=box[:4]
    for i,(side,mano) in enumerate([('left',run_mano_left),('right',run_mano)]):
        folder=out/side;folder.mkdir(exist_ok=True)
        joints=np.full((n,21,3),np.nan);vertices=np.full((n,778,3),np.nan)
        if valid[i].any():
            # Retain all original MANO parameters, but do not generate geometry for invalid frames.
            ids=np.flatnonzero(valid[i])
            body=mano(trans[i:i+1,ids],rot[i:i+1,ids],pose[i:i+1,ids],betas=betas[i:i+1,ids])
            joints[ids]=body['joints'][0].cpu().numpy();vertices[ids]=body['vertices'][0].cpu().numpy()
        wrist,usable=wrist_from_joints(joints,valid[i])
        usable &= np.isfinite(vertices).all(axis=(1,2))
        wrist[~usable]=np.nan;joints[~usable]=np.nan;vertices[~usable]=np.nan
        infilled=usable&~direct[i];box_filled=direct[i]&~detected[i]
        np.savez_compressed(folder/'wrist_track.npz',time=np.arange(n)/fps,poses=wrist,presence=usable,
            confidence=usable.astype(float),coordinate_frame='camera',camera_compensated=False,
            estimator='hawor',native_infiller=True,detected=detected[i],direct=direct[i],infilled=infilled,
            box_interpolated=box_filled,track_kind='hawor_wrist_palm')
        np.savez_compressed(folder/'all_hand_meshes.npz',**{side+'_joints':joints,side+'_vertices':vertices,
            side+'_valid':usable,side+'_detected':detected[i],side+'_direct':direct[i],
            side+'_infilled':infilled,side+'_box_interpolated':box_filled},coordinate_frame='camera')
        root,fingers,shape=parameters[i];ids=np.flatnonzero(direct[i]&np.isfinite(root).all(-1))
        np.savez_compressed(folder/'mano_parameters.npz',frame_ids=ids,global_orient=root[ids],hand_pose=fingers[ids],betas=shape[ids])
        report=dict(method='Native HaWoR detector/tracker + temporal MANO + bimanual motion infiller',side=side,
            coordinate_frame='camera',camera_compensation=False,frames=n,valid_frames=np.flatnonzero(usable).tolist(),
            detected_frames=np.flatnonzero(detected[i]).tolist(),direct_frames=np.flatnonzero(direct[i]).tolist(),
            infilled_frames=np.flatnonzero(infilled).tolist(),invalid_frames=np.flatnonzero(~usable).tolist(),
            box_interpolated_frames=np.flatnonzero(box_filled).tolist(),focal_px=focal,elapsed_s=time.monotonic()-started,
            native_root=str(native),native_infiller=True,infiller_camera_assumption='static',slam=False,
            limitations='Infiller predicts motion priors; finite output does not verify visibility, exit from image or physical contact',
            confidence_semantics='Finite usable estimate, not observation probability',annotation_reads=0)
        (folder/'reconstruction_timing.json').write_text(json.dumps(report,indent=2))
        (folder/'detections.json').write_text(json.dumps(dict(side=side,observed_indices=np.flatnonzero(detected[i]).tolist(),
            scores=scores[i].tolist(),boxes=boxes[i].tolist()),indent=2))


if __name__=='__main__':main()
