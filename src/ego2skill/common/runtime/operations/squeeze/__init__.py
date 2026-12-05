"""Adapter for the existing physically tested squeeze controller."""
from ego2skill.common.runtime.in_hand import validate
SPEC=dict(owns=['fingers'],description='Moving-part pad servo; wrist remains on its trajectory.')


def replaces_grip(op):return op.get('controller')=='surface_contact'


def step(scene,side,op,progress,base,previous,controller,elapsed,dt,cache,key,state):
    from ego2skill.common.runtime.in_hand import apply,surface_step
    if op.get('controller')=='surface_contact':
        joints,report=surface_step(scene,side,op,progress,base['joints'],elapsed,dt,cache,key)
    else:joints,report=apply(scene,side,op,progress,base['joints'],previous['joints'],controller,dt)
    return dict(joints=joints),report
