"""Shared SI field names for passive reconstructed one-axis joints."""

DEFAULT_HINGE_DAMPING_NMS_RAD = .5

def fields(motion):
    if motion == 'hinge':
        return ('range_rad', 'initial_rad', 'stiffness_Nm_rad', 'damping_Nms_rad', 'spring_reference_rad')
    if motion == 'slide':
        return ('range_m', 'initial_m', 'stiffness_N_m', 'damping_Ns_m', 'spring_reference_m')
    raise ValueError('Expected hinge or slide')


def name(body):
    return body['name'] + '_' + body['motion']
