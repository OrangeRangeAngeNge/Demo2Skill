"""Read-only RGB/VGGT grounding queries. Never modifies cameras, geometry or lighting."""
from pathlib import Path
import argparse,json,numpy as np,cv2
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',type=Path,default=Path('evidence/vggt'));sub=p.add_subparsers(dest='command',required=True)
sub.add_parser('info');q=sub.add_parser('region');q.add_argument('--frame',type=int,required=True);q.add_argument('--bbox',type=float,nargs=4,required=True);q.add_argument('--confidence',type=float,default=None);q.add_argument('--out',type=Path);q.add_argument('--mask',type=Path)
a=p.parse_args();c=json.loads((a.evidence/'cameras.json').read_text())
if a.command=='info':print(json.dumps(c,indent=2));raise SystemExit
z=np.load(a.evidence/'predictions.npz');ids=z['frame_ids'].tolist()
if a.frame not in ids:raise ValueError(f'No inferred pose for frame {a.frame}; available={ids}')
j=ids.index(a.frame);depth=z['depth'][j,...,0];h,w=depth.shape;ow,oh=c['original_image_size'];prep=c['preprocessing'];rh=prep['resized_height'];off=prep['center_crop_y']
v,u=np.mgrid[:h,:w];ou=u*ow/518;ov=(v+off)*oh/rh;x0,y0,x1,y1=a.bbox;conf=z['depth_conf'][j]
if a.confidence is None:a.confidence=json.loads((a.evidence/'report.json').read_text()).get('confidence_threshold',5)
valid=(ou>=x0)&(ou<x1)&(ov>=y0)&(ov<y1)&(conf>=a.confidence)&np.isfinite(depth)&(depth>0)
if a.mask:
 mask=cv2.imread(str(a.mask),0)
 if mask is None:raise ValueError('Cannot read mask')
 valid &= mask[np.clip(ov.astype(int),0,oh-1),np.clip(ou.astype(int),0,ow-1)]>0
K=z['intrinsics'][j];xyz=np.stack([(u-K[0,2])/K[0,0]*depth,(v-K[1,2])/K[1,1]*depth,depth],-1)[valid];pose=np.array(c['frames'][j]['camera_to_world']);pts=xyz@pose[:3,:3].T+pose[:3,3]
if len(pts)<20:raise ValueError(f'Only {len(pts)} reliable samples; lower confidence or choose another region')
center=np.median(pts,axis=0);_,_,basis=np.linalg.svd(pts-center,full_matrices=False);normal=basis[-1];dist=np.abs((pts-center)@normal)
r={'frame':a.frame,'samples':len(pts),'coordinates':'raw VGGT world, arbitrary scale; no metric or gravity guarantee','bbox_original_pixels':a.bbox,'median':center.tolist(),'quantiles_02_98':np.quantile(pts,[.02,.98],axis=0).tolist(),'PCA_axes_rows':basis.tolist(),'plane_normal':normal.tolist(),'median_plane_residual':float(np.median(dist)),'source_camera':c['frames'][j]}
if a.out:
 import trimesh
 a.out.parent.mkdir(parents=True,exist_ok=True);trimesh.points.PointCloud(pts[::max(1,len(pts)//100000)]).export(a.out);r['export']=str(a.out)
print(json.dumps(r,indent=2))
