"""Joint VGGT video reconstruction; outputs remain independent of Blender/MoGe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))


def raster(points, colors, extrinsic, K, width, height):
    camera = points @ extrinsic[:3,:3].T + extrinsic[:3,3]
    z = camera[:,2]
    valid = np.isfinite(camera).all(1) & (z > 1e-6)
    camera, z, colors = camera[valid], z[valid], colors[valid]
    uv = camera @ K.T
    uv = np.rint(uv[:,:2] / z[:,None]).astype(int)
    valid = (uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=0)&(uv[:,1]<height)
    uv,z,colors=uv[valid],z[valid],colors[valid]
    pixel=uv[:,1]*width+uv[:,0]
    order=np.argsort(z)
    _,first=np.unique(pixel[order],return_index=True)
    chosen=order[first]
    image=np.full((height*width,3),32,np.uint8)
    depth=np.zeros(height*width,np.float32)
    image[pixel[chosen]]=colors[chosen];depth[pixel[chosen]]=z[chosen]
    return image.reshape(height,width,3),depth.reshape(height,width)


def native_intrinsics(K, original_size):
    """Invert VGGT crop preprocessing, including portrait center cropping."""
    width,height=original_size
    resized_h=round(height*(518/width)/14)*14
    result=np.asarray(K,float).copy()
    result[1,2]+=max(0,(resized_h-518)//2)
    result[0]*=width/518;result[1]*=height/resized_h
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--video',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--frames',type=int,default=48)
    ap.add_argument('--confidence',type=float,default=5.)
    args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    dump(out/'status.json',dict(status='running',stage='extract_frames'))
    cap=cv2.VideoCapture(str(args.video));total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
    if total<2 or fps<=0 or args.frames<2:raise ValueError("VGGT needs at least two video frames and positive FPS")
    ids=np.unique(np.linspace(0,total-1,min(total,args.frames)).round().astype(int))
    frames=out/'images';frames.mkdir(exist_ok=True);paths=[];original_size=None
    for fid in ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES,int(fid));ok,img=cap.read()
        if not ok:raise RuntimeError(f'Cannot decode frame {fid}')
        original_size=[img.shape[1],img.shape[0]]
        path=frames/f'{fid:06d}.png';cv2.imwrite(str(path),img);paths.append(str(path))
    cap.release()
    import torch
    import trimesh
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    checkpoint=Path(os.environ.get('EGO2SKILL_VGGT_CHECKPOINT',str(Path(os.environ['TORCH_HOME'])/'hub/checkpoints/model.pt')))
    print(f'Loading {checkpoint}, jointly inferring {len(paths)} frames',flush=True)
    model=VGGT();model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True));model.eval().cuda()
    images=load_and_preprocess_images(paths).cuda()
    dump(out/'status.json',dict(status='running',stage='joint_inference',frames=len(ids),input_shape=list(images.shape)))
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(),torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred=model(images)
        E,K=pose_encoding_to_extri_intri(pred['pose_enc'],images.shape[-2:])
    arrays={k:pred[k][0].float().cpu().numpy() for k in ('depth','depth_conf','world_points','world_points_conf')}
    E=E[0].float().cpu().numpy();K=K[0].float().cpu().numpy()
    colors=(images.permute(0,2,3,1).float().cpu().numpy()*255).round().astype(np.uint8)
    peak=torch.cuda.max_memory_allocated()/2**30
    if not all(np.isfinite(x).all() for x in [E,K,*arrays.values()]):raise RuntimeError('Nonfinite predictions')
    np.savez_compressed(out/'predictions.npz',frame_ids=ids,extrinsics_world_to_camera=E,intrinsics=K,**arrays)
    points=unproject_depth_map_to_point_map(arrays['depth'],E,K)
    depth=arrays['depth'][...,0];confidence=arrays['depth_conf']
    valid=(confidence>=args.confidence)&(depth>0)&np.isfinite(points).all(-1)
    # Reject depth discontinuities; keep the unfiltered predictions for review.
    dx=np.abs(np.diff(depth,axis=2,prepend=depth[:,:,:1]));dy=np.abs(np.diff(depth,axis=1,prepend=depth[:,:1,:]))
    valid &= (dx<.05*depth)&(dy<.05*depth)
    xyz=points[valid];rgb=colors[valid]
    if not len(xyz):raise RuntimeError('No points survive requested confidence threshold; predictions retained')
    dump(out/'status.json',dict(status='running',stage='export_and_review',retained_points=len(xyz)))
    # Voxel-average all accepted samples, scale expressed only in VGGT coordinates.
    voxel=float(np.median(depth[valid])*.002)
    cells=np.floor(xyz/voxel).astype(np.int64)
    _,inverse=np.unique(cells,axis=0,return_inverse=True)
    count=np.bincount(inverse)
    fused=np.column_stack([np.bincount(inverse,weights=xyz[:,i])/count for i in range(3)])
    fused_rgb=np.column_stack([np.bincount(inverse,weights=rgb[:,i])/count for i in range(3)]).round().astype(np.uint8)
    trimesh.points.PointCloud(fused,fused_rgb).export(out/'reconstruction.ply')
    rng=np.random.default_rng(0);idx=rng.choice(len(fused),min(len(fused),500000),replace=False)
    scene=trimesh.Scene(trimesh.points.PointCloud(fused[idx],fused_rgb[idx]))
    scene.export(out/'reconstruction.glb')
    H,W=depth.shape[1:];cams=[]
    for j,fid in enumerate(ids):
        world_to_camera=np.eye(4);world_to_camera[:3]=E[j]
        native_K=native_intrinsics(K[j],original_size)
        cams.append(dict(frame=int(fid),time_s=float(fid/fps),world_to_camera=world_to_camera.tolist(),camera_to_world=np.linalg.inv(world_to_camera).tolist(),intrinsics_model=K[j].tolist(),intrinsics_original=native_K.tolist()))
    dump(out/'cameras.json',dict(convention='OpenCV world-to-camera extrinsics; arbitrary VGGT scale, not metric or Z-up',model_image_size=[W,H],original_image_size=original_size,preprocessing=dict(mode='crop',resize_width=518,resized_height=round(original_size[1]*(518/original_size[0])/14)*14,center_crop_y=max(0,(round(original_size[1]*(518/original_size[0])/14)*14-518)//2)),frames=cams))
    review=out/'multiview';review.mkdir(exist_ok=True);panels=[];metrics=[]
    for j in np.unique(np.linspace(0,len(ids)-1,9).round().astype(int)):
        # Exclude the target frame's own points: a same-frame reprojection is tautological.
        others=valid.copy();others[j]=False
        render,z=raster(points[others],colors[others],E[j],K[j],W,H)
        source=colors[j];overlay=cv2.addWeighted(source,.5,render,.5,0)
        covered=z>0;test=covered&valid[j]
        residual=np.abs(z[test]-depth[j][test])/np.maximum(depth[j][test],1e-6)
        metric=dict(frame=int(ids[j]),time_s=float(ids[j]/fps),coverage=float(covered.mean()),median_relative_depth_difference=float(np.median(residual)) if len(residual) else None,scope='Other-frame point reprojection; shared joint inference, not held-out independent accuracy')
        metrics.append(metric)
        for suffix,img in [('source',source),('other_views',render),('overlay',overlay)]:cv2.imwrite(str(review/f'{ids[j]:06d}_{suffix}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        row=np.hstack([source,render,overlay]);row=cv2.copyMakeBorder(row,24,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(row,f'frame {ids[j]} | RGB / other-frame cloud / overlay',(8,17),0,.45,(255,255,255),1)
        panels.append(row)
    cv2.imwrite(str(review/'comparison.jpg'),cv2.cvtColor(np.vstack(panels),cv2.COLOR_RGB2BGR))
    # Novel orbit views of the reconstructed colored geometry.
    center=np.median(fused,axis=0);span=np.linalg.norm(np.percentile(fused,95,axis=0)-np.percentile(fused,5,axis=0));views=[]
    for angle in (0.,.6,-.6):
        eye=center+span*np.array([np.sin(angle),-.18,-np.cos(angle)])
        forward=(center-eye);forward/=np.linalg.norm(forward)
        right=np.cross(np.array([0.,1.,0.]),forward);right/=np.linalg.norm(right)
        down=np.cross(forward,right);rotation=np.stack([right,down,forward]);ex=np.column_stack([rotation,-rotation@eye])
        image,_=raster(fused,fused_rgb,ex,np.array([[700,0,480],[0,700,360],[0,0,1]]),960,720)
        views.append(image)
    cv2.imwrite(str(out/'overview.jpg'),cv2.cvtColor(np.hstack(views),cv2.COLOR_RGB2BGR))
    report=dict(status='complete',method='VGGT joint feed-forward reconstruction',video=str(args.video.resolve()),video_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),total_video_frames=total,processed_frames=ids.tolist(),input_shape=list(images.shape),confidence_threshold=args.confidence,confidence_percentiles=np.percentile(confidence,[0,10,25,50,75,90,100]).tolist(),retained_samples=len(xyz),fused_points=len(fused),voxel_size_model_units=voxel,peak_gpu_gib=peak,elapsed_s=time.monotonic()-started,multiview=metrics,limitations=['Point cloud, not completed watertight mesh or articulated simulation','Scale and coordinate orientation are model-defined, not measured metres or floor-aligned','48-frame joint inference; unsampled frames have no predicted pose' if len(ids)==48 else 'Only selected frames have predicted poses','No bundle adjustment; confidence threshold is not a calibrated probability','View-dependent reflections, occlusion boundaries and unobserved surfaces can remain inaccurate'])
    dump(out/'report.json',report);dump(out/'status.json',dict(status='complete',report=str(out/'report.json')))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
