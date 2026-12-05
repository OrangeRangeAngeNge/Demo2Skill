"""Small immutable identities for observed grasps and executed state handoffs."""
from pathlib import Path
import hashlib
import numpy as np


def state_key(context):
    key = hashlib.sha256(Path(context['initial_state']).read_bytes()).hexdigest()
    if context.get('state_key', key) != key:
        raise ValueError('Initial state changed after planning')
    return key


def binding(event):
    obj = event['object']  # Missing is never interpreted as an empty hand.
    if obj is not None and (not isinstance(obj, str) or not obj or not isinstance(event.get('grasp_id'), str) or not event['grasp_id']):
        raise ValueError('Every acquisition needs an explicit object and grasp_id')
    return dict(object=obj, grasp_id=event.get('grasp_id') if obj else None)


def phases(hand):
    """Normalize a single hand event into a one-element phase list."""
    if isinstance(hand, list) and not hand:
        raise ValueError('Use an explicit object:null phase for an empty hand')
    return hand if isinstance(hand, list) else [hand]


def events(plan):
    for side, hand in plan['hands'].items():
        for i, event in enumerate(phases(hand)):
            key = (event.get('grasp_id') or f'{side}:{i}') if isinstance(hand, list) else side
            yield side, key, event


def candidate(context, event, hand):
    expected = dict(binding(event), state_key=state_key(context))
    for key, value in expected.items():
        if key in hand and hand[key] != value:
            raise ValueError(f'Candidate {key} differs from this acquisition')
    return dict(hand, **expected)


def handoff(context, result):
    """Accept only the exact saved last integration state of the executed scene."""
    import mujoco
    from .physics import STATE_FIELDS
    if not result['simulation_complete'] or not result['replay']['passed']:
        raise ValueError('Incomplete or non-replayable execution cannot be handed off')
    if result['state_key'] != state_key(context):
        raise ValueError('Execution did not start from this episode state')
    output = Path(result['output']).resolve()
    final = Path(result['final_state']).resolve()
    if final != output / 'final_state.npz':
        raise ValueError('Final state must belong to the selected execution')
    model = mujoco.MjModel.from_binary_path(str(output / 'scene.mjb'))
    data = mujoco.MjData(model)
    with np.load(output / 'trajectory.npz', allow_pickle=False) as trajectory:
        mujoco.mj_setState(model, data, trajectory['state'][-1], int(trajectory['state_spec']))
    with np.load(final, allow_pickle=False) as saved:
        for key in (*STATE_FIELDS, 'time'):
            if key not in saved or not np.array_equal(saved[key], np.asarray(getattr(data, key))):
                raise ValueError(f'Final state is not the executed state: {key}')
        if 'integration_state' in saved:
            from .state import snapshot
            if not np.array_equal(saved['integration_state'], snapshot(model, data)['integration_state']):
                raise ValueError('Final integration state is not the executed state')
    following = dict(context, initial_state=str(final), continuation=True)
    following.pop('state_key', None)
    return dict(following, state_key=state_key(following), previous_execution=str(output))
