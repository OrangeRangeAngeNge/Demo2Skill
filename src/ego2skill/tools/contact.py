"""Input: rigid/flex native contact. Output: body IDs for each contact side; never index geom -1."""
import numpy as np


def bodies(model, contact, side):
    geom = int(contact.geom[side])
    if geom >= 0:
        return {int(model.geom_bodyid[geom])}
    flex = int(contact.flex[side])
    if flex < 0:
        return set()
    offset = int(model.flex_vertadr[flex])
    vertex = int(contact.vert[side])
    if vertex >= 0:
        vertices = [vertex]
    else:
        element = int(contact.elem[side])
        count = int(model.flex_dim[flex])+1
        if element < 0:
            return set()
        address = int(model.flex_elemdataadr[flex])+element*count
        vertices = model.flex_elem[address:address+count]
    return set(map(int, model.flex_vertbodyid[offset+np.asarray(vertices, dtype=int)]))
