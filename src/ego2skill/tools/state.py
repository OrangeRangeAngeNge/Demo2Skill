"""Input: native MuJoCo data/NPZ. Output: complete continuation state, including plasticity."""
import mujoco
import numpy as np

STATE_FIELDS = ('qpos', 'qvel', 'act', 'ctrl', 'mocap_pos', 'mocap_quat',
                'qacc_warmstart', 'qfrc_applied', 'xfrc_applied', 'userdata', 'eq_active')
if hasattr(mujoco.MjData, 'plastic'):
    STATE_FIELDS += ('plastic',)


def snapshot(model, data):
    """Save readable state arrays plus the authoritative full integration vector."""
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, data, state, spec)
    return dict({k: np.array(getattr(data, k), copy=True) for k in STATE_FIELDS},
                time=np.asarray(data.time), integration_state=state, state_spec=int(spec),
                mujoco_version=mujoco.__version__)


def restore(model, data, saved):
    """Restore full integration state (preserving plasticity when present)."""
    if 'integration_state' in saved:
        if str(saved['mujoco_version']) != mujoco.__version__:
            raise ValueError('Native state requires the same MuJoCo version; rebuild/re-execute under the selected runtime')
        spec = int(saved['state_spec'])
        if saved['integration_state'].shape != (mujoco.mj_stateSize(model, spec),):
            raise ValueError('Initial integration state shape mismatch')
        mujoco.mj_setState(model, data, saved['integration_state'], spec)
    elif getattr(data, 'plastic', np.empty(0)).size and 'plastic' not in saved:
        raise ValueError('Plastic model requires a saved plastic state')
    for key in STATE_FIELDS:
        if key in saved:
            target = getattr(data, key)
            if target.shape != saved[key].shape:
                raise ValueError(f'Initial state shape mismatch: {key}')
            target[:] = saved[key]
    if 'time' in saved:
        data.time = float(saved['time'])
