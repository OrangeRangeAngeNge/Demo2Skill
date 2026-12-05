"""Input: video, scene and initial state. Output: one Codex plan, with observed hand tracks attached."""
from pathlib import Path
from ego2skill.tools.agent import session
from ego2skill.tools.io import write
from ego2skill.tools.observe import contact_sheet, track


PROMPT = '''Inspect the complete source video, source.jpg, the calibrated cameras and the
current scene using the available tools. In ONE response, split the task into useful
cooperative episodes and describe every hand operation in detail. Return JSON:
{episodes:[{interval:[source_start,source_end],intent:string,
 hands:{left/right:[{object:exact_body_name_or_null,grasp_id:unique_string,
  grasp:source_seconds,release:source_seconds,initially_held:boolean,
  contact_mode:hold|stabilize|contact,observation_interval:[source_start,source_end],
  mapping:{coordinate_frame:"camera",scale:positive,rotation:3x3},
  description:{purpose:string,contact_region:string,motion:string,
   coordination:string,completion:string,uncertainty:string},goals:[goal]}]},
 goals:[goal],intent_criteria:[strings],
 constraints:[{type:"before",first:phase_id,second:phase_id} OR
              {type:"covers",support:phase_id,action:phase_id}],limitations:[strings]}],
 limitations:[strings]}.
A goal is {body:name,pose:world_xyz_wxyz,position_tolerance_m:number,
rotation_tolerance_rad:number,basis:string}, {joint:name,value:number,
tolerance:number,basis:string}, {flex:name,metric:"length",value:metres,
tolerance:metres,basis:string}, or {flex:name,metric:"winding",body:contact_body,
axis_local:xyz,point_local_m:xyz,min_abs_winding:number,min_force_N:number,basis:string}.

Use the source clock to describe observations. Cover the task with useful shared
boundaries; keep coupled actions together. Include reacquisitions and transitions
between contact modes. Empty-hand motion between interactions is implicit; an
inactive hand can be [{object:null}]. Give every participating hand a camera-space
mapping and unique phase IDs, e.g. e000:right:0. These are observations and references,
not execution-time locks. The downstream agent can change duration and phase timing.
One hand may support or manipulate several objects simultaneously: overlapping
phases are allowed. Preserve each object's identity rather than choosing one default.

Read context.initial_hand_support. Describe observed initial support, including
simultaneous or indirect support through other objects. Do not invent a pickup,
table support, release or independent rigid grasp. Use hold for retained grasp,
stabilize for keeping an object stationary, and contact for sliding, pushing,
rolling or pressing. Explain how contacts are acquired, maintained and changed,
which fingers/regions act, object-relative motion, cooperation, and uncertainty.
Describe the initial grip and later manipulation separately where useful.

Use video for task intent and direction; privileged body poses, dimensions, joint
axes/ranges and destination geometry for approximate measurable completion goals.
Distinguish the intended articulation or relative motion from merely moving the
whole assembly. Give intermediate goals at relevant phases and final goals at
episode level, with evidence and tolerance rationale. Exact video endpoints are not
required. If a useful measurable goal cannot be established, explain the gap in
limitations/goal_unavailable_reason; do not substitute a trivial target or fabricate
measurements. Flexible-object goals must describe deformation/contact, not only a
rigid root pose or preserved cord length.

Intent criteria should state observable execution, required contact/support,
bimanual cooperation where relevant, and intended result, including prohibited
shortcuts. Timing dependencies are references, not hard gates. For later episodes,
explain dependencies on the preceding physical result; execution inherits the actual
state. Read relevant preserved skills if useful. HaWoR wrist and full human-node
observations will be attached automatically after this response; downstream
alignment handles camera compensation and robot retargeting.'''


def run(context, root, config):
    """One planning call. Python saves the response and attaches tracks; it does not judge the plan."""
    root = Path(root)
    sheet = contact_sheet(context['video'], root/'source.jpg')
    agent = session(root, 'orchestration', config, context)
    answer = agent.ask(PROMPT, images=[sheet['path']])
    write(root/'episodes.json', answer)
    tracks = {}
    for i, plan in enumerate(answer['episodes']):
        for side, hand in plan['hands'].items():
            if not any(event.get('object') for event in hand):
                continue
            if side not in tracks:
                backend = context.get('hand_tracker', 'hawor')
                kwargs = dict(camera_poses=context['camera_poses']) if backend == 'hawor' and context.get('camera_poses') else {}
                tracks[side] = track(context['video'], root/'tracking', side, backend, **kwargs)
            for event in hand:
                event['track'] = tracks[side]['path']
                if 'hand_track' in tracks[side]:
                    event['hand_track'] = tracks[side]['hand_track']
        write(root/'episodes'/f'{i:03d}'/'plan.json', plan)
    write(root/'episodes.json', answer)
    return answer['episodes']
