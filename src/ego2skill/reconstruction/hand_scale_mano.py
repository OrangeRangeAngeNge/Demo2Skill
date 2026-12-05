"""HaWoR-environment worker. Input: fixed identity + poses; output: posed metric MANO meshes.

No image inference here: the visual agent estimates and refines MANO pose from RGB feedback.
"""
import inspect
import json
from pathlib import Path
import sys
import numpy as np


def main(request, output, hawor_root):
    # Compatibility required by the existing MANO pickle/chumpy runtime.
    inspect.getargspec = inspect.getfullargspec
    for key, value in dict(bool=bool, int=int, float=float, complex=complex, object=object, str=str, unicode=str).items():
        if key not in np.__dict__:
            setattr(np, key, value)
    sys.path.insert(0, hawor_root)
    import torch
    from lib.models.mano_wrapper import MANO
    from smplx.lbs import batch_rodrigues
    torch.set_num_threads(2)
    data = json.loads(Path(request).read_text())
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    reference = data['reference']
    betas = torch.tensor(reference['betas'], dtype=torch.float32).reshape(1, 10)
    scale = float(reference['scale'])
    if not np.isfinite(scale) or scale <= 0 or not torch.isfinite(betas).all():
        raise ValueError('Invalid fixed MANO reference')
    model = MANO(model_path=str(Path(hawor_root)/'_DATA/data/mano'), is_rhand=True)
    metadata = []
    with torch.no_grad():
        for index, hand in enumerate(data['hands']):
            pose = torch.tensor(hand['hand_pose'], dtype=torch.float32).reshape(15, 3)
            result = model(betas=betas, hand_pose=batch_rodrigues(pose).reshape(1, 15, 3, 3))
            vertices = result.vertices[0]-result.joints[0, 0]
            joints = result.joints[0]-result.joints[0, 0]
            mirror = torch.tensor([-1., 1., 1.] if hand['side'] == 'left' else [1., 1., 1.])
            rotation = batch_rodrigues(torch.tensor([hand['global_orient']], dtype=torch.float32))[0]
            camera = np.asarray(hand['camera_to_world'], float)
            def world(points):
                xyz = (points*mirror)@rotation.T*scale+torch.tensor(hand['translation_m'])
                return xyz.numpy()@camera[:3, :3].T+camera[:3, 3]
            verts = world(vertices)
            nodes = world(joints)
            faces = model.faces[:, [0, 2, 1]] if hand['side'] == 'left' else model.faces
            path = out/f'hand_{index}.obj'
            with path.open('w') as stream:
                for vertex in verts:
                    stream.write('v '+' '.join(map(str, vertex))+'\n')
                for face in faces:
                    stream.write('f '+' '.join(str(x+1) for x in face)+'\n')
            metadata.append(dict(mesh=str(path), joints_world_m=nodes.tolist()))
    (out/'hands.json').write_text(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
