"""Trusted hand-operation plugins; explicit wrist/finger ownership and JSON state."""
from importlib import import_module
from pkgutil import iter_modules
import numpy as np


def catalog():return {p.name:load(p.name).SPEC for p in iter_modules(__path__) if p.ispkg}


def load(name):
    if not isinstance(name,str) or not name.isidentifier() or name.startswith('_'):raise ValueError('Invalid hand operation type')
    module=import_module(__name__+'.'+name)
    if not set(module.SPEC['owns'])<= {'wrist','fingers'}:raise ValueError('Invalid operation channel ownership')
    return module


def validate(scene,side,operation,object_name):
    return load(operation['type']).validate(scene,side,operation,object_name)


def replaces_grip(operation):
    if not operation:return False
    plugin=load(operation['type'])
    return plugin.replaces_grip(operation) if hasattr(plugin,'replaces_grip') else 'fingers' in plugin.SPEC['owns']


def step(scene,side,operation,progress,base,previous,controller,elapsed,dt,cache,key,state):
    plugin=load(operation['type'])
    updates,report=plugin.step(scene,side,operation,progress,base,previous,controller,elapsed,dt,cache,key,state)
    allowed=set()
    if 'wrist' in plugin.SPEC['owns']:allowed.update(['wrist_pos','wrist_quat'])
    if 'fingers' in plugin.SPEC['owns']:allowed.add('joints')
    if set(updates)-allowed:raise ValueError('Operation wrote an unowned command channel')
    if ('wrist_pos' in updates)!=('wrist_quat' in updates):raise ValueError('Operation wrist command requires both position and quaternion')
    result={k:np.asarray(v).copy() for k,v in base.items()};result.update(updates)
    return result,report
