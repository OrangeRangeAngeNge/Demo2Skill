"""Assemble reconstructed passive objects with the Sharpa Wave dexterous hand asset."""
import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path
import mujoco
import numpy as np
from ego2skill.dataset import dump
from .scene import build as build_objects

SIDES = ("left", "right")
DEFAULT_PROFILE = "contact_tuned"
CONTACT_QUALIFICATION = dict(max_slip_m=.020, max_rotation_slip_rad=.5, max_penetration_m=.005)


def _assets_root():
    env = os.environ.get("DEMO2SKILL_ASSETS_DIR")
    return Path(env).resolve() if env else Path(__file__).resolve().parents[3]


def _add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def _build_hand_scene(run, assets_root):
    root = ET.Element("mujoco", model="demo2skill_bimanual_scene")
    _add(root, "compiler", angle="radian", autolimits="true")
    _add(root, "option", timestep=".001", integrator="implicitfast", cone="elliptic", iterations="80", gravity="0 0 -9.81")
    _add(root, "size", njmax="10000", nconmax="3000")
    visual = _add(root, "visual")
    _add(visual, "global", offwidth="960", offheight="720")
    _add(visual, "headlight", ambient=".45 .45 .45", diffuse=".6 .6 .6")
    asset = _add(root, "asset")
    world = _add(root, "worldbody")
    actuator = _add(root, "actuator")
    contact = _add(root, "contact")
    equality = _add(root, "equality")
    for side in SIDES:
        xml_path = assets_root / f"third_party/sharpa_wave/{side}_hand.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing Sharpa Wave hand XML: {xml_path} (set DEMO2SKILL_ASSETS_DIR)")
        src = ET.parse(xml_path).getroot()
        for element in src.iter():
            for attr in ("name", "class", "childclass", "mesh", "material", "joint", "body1", "body2", "site", "tendon"):
                if attr in element.attrib:
                    element.set(attr, f"{side}__{element.get(attr)}")
            if element.tag == "mesh" and "file" in element.attrib:
                element.set("file", f"../third_party/sharpa_wave/assets/{side}/{element.get('file')}")
            if element.tag == "joint" and "name" in element.attrib:
                element.set("solreflimit", ".003 1")
                element.set("solimplimit", ".99 .999 .001 .5 2")
        root.append(copy.deepcopy(src.find("default")))
        asset.extend(src.find("asset"))
        hand = src.find("worldbody/body")
        hand.set("pos", f"{.3 if side == 'right' else -.3} -.1 .15")
        hand.set("gravcomp", "1")
        _add(hand, "freejoint", name=f"{side}_root")
        world.append(hand)
        _add(world, "body", name=f"{side}_target", mocap="true", pos=hand.get("pos"))
        _add(equality, "weld", name=f"{side}_wrist_drive", body1=f"{side}_target", body2=hand.get("name"),
             solref=".003 1", solimp=".99 .999 .001 .5 2", torquescale="1")
        contact.extend(src.find("contact"))
        for old in src.find("actuator"):
            kp = float(old.get("gainprm", old.get("kp", "4")))
            joint = src.find(f".//joint[@name='{old.get('joint')}']")
            _add(actuator, "position", name=old.get("name"), joint=old.get("joint"),
                 ctrlrange=old.get("ctrlrange", joint.get("range")), kp=kp * 4, kv=str(max(.04, kp * .06) * 2))
    _add(world, "light", pos="0 -.3 1.5", dir="0 0 -1", diffuse=".9 .9 .9")
    _add(world, "light", pos="-.6 .8 1", dir=".3 -.3 -1", diffuse=".5 .5 .5")
    ET.indent(root)
    ET.ElementTree(root).write(run / "outputs/scene.xml", encoding="unicode")
    dump(run / "outputs/controller_configuration.json", dict(
        finger_position_gain_multiplier=4, finger_damping_multiplier=2, velocity_feedforward=True,
        wrist_time_constant_seconds=.003, wrist_rotation_length_scale=1., joint_limit_time_constant_seconds=.003,
        upstream_joint_torque_limits_preserved=True))


def build(scene, run, physics_profile=DEFAULT_PROFILE, hand_collision="mesh"):
    if hand_collision not in ("mesh", "capsule"):
        raise ValueError("Unknown hand collision mode: " + str(hand_collision))
    run = Path(run)
    assets_root = _assets_root()
    (run / "outputs").mkdir(parents=True, exist_ok=True)
    if not (run / "third_party").exists():
        (run / "third_party").symlink_to(
            assets_root / "third_party", target_is_directory=True
        )
    gm, gd = build_objects(scene, run / "object_model")
    _build_hand_scene(run, assets_root)
    path = run / "outputs/scene.xml"
    tree = ET.parse(path)
    root = tree.getroot()
    world = root.find("worldbody")
    for node in list(world):
        if node.tag in ("geom", "camera"):
            world.remove(node)
    object_root=ET.parse(run / "object_model/scene.xml").getroot()
    object_assets=object_root.find("asset")
    if object_assets is not None:
        assets=root.find("asset")
        if assets is None:assets=ET.SubElement(root,"asset")
        for node in object_assets:assets.append(copy.deepcopy(node))
    objworld = object_root.find("worldbody")
    for node in objworld:
        if node.tag != "light":
            world.append(copy.deepcopy(node))
    if scene.get("collision_backend")=="legacy":
        option=root.find("option")
        flag=option.find("flag")
        if flag is None:flag=ET.SubElement(option,"flag")
        flag.set("nativeccd","disable")
    tree.write(path, encoding="unicode")
    if hand_collision == "mesh":
        from .hand_collision import apply as apply_hand_collision
        apply_hand_collision(path)
    configure(run, physics_profile)
    m = mujoco.MjModel.from_xml_path(str(path))
    d = mujoco.MjData(m)
    for b in scene["bodies"]:
        if b["motion"] in ("hinge", "slide"):
            from .joints import fields, name
            d.qpos[m.joint(name(b)).qposadr[0]] = b["joint"][fields(b["motion"])[1]]
    mujoco.mj_forward(m, d)
    np.save(run / "initial_qpos.npy", d.qpos)
    dump(
        run / "scene.json",
        dict(
            representation="general",
            hand_collision=hand_collision,
            body_names=[b["name"] for b in scene["bodies"]],
            objects=[dict(name=b["name"]) for b in scene["bodies"]],
            object_actuators=0,
            hand_object_attachments=0,
            wrist_drives="two mocap-to-wrist constraints approximate robot arms, native finger actuators",
            source_scene=str(run / "execution_scene.json"),
        ),
    )
    return m, d

def configure(run, name=DEFAULT_PROFILE):
    if name not in ("native", "contact_tuned"):
        raise ValueError("Unknown physics profile")
    run = Path(run)
    if name == "contact_tuned":
        apply_contact_profile(run / "outputs/scene.xml")
    dump(run / "physics_profile.json", dict(
        name=name, normal_force_per_finger_N=20 if name == "contact_tuned" else None,
        finger_kp=300 if name == "contact_tuned" else None, native_mocap_wrists=True,
        qualification_overrides=CONTACT_QUALIFICATION if name == "contact_tuned" else {},
        object_mass_and_geometry_preserved=True))

def apply_contact_profile(path):
 tree=ET.parse(path);root=tree.getroot();m=mujoco.MjModel.from_xml_path(str(path));handgeom=[];objects=[]
 for g in range(m.ngeom):
  n=m.geom(g).name or '';b=m.body(int(m.geom_bodyid[g])).name or ''
  if b.startswith(('right__','left__')) and m.geom_contype[g]:handgeom.append(n)
  elif not b.startswith(('right__','left__')) and m.geom_contype[g]:objects.append(n)
 for node in root.findall('.//worldbody//joint'):
  if node.get('name','').startswith(('right__','left__')):
   node.set('armature','1');node.set('damping','0');node.set('frictionloss','0');node.set('actuatorfrclimited','false')
 for node in root.findall('./actuator/position'):
  node.set('kp','300');node.attrib.pop('kv',None);node.set('dampratio','1');node.set('forcelimited','false')
 contact=root.find('contact')
 if contact is None:contact=ET.SubElement(root,'contact')
 for p in list(contact):
  if p.tag=='pair' and ((p.get('geom1') in handgeom and p.get('geom2') in objects) or (p.get('geom2') in handgeom and p.get('geom1') in objects)):contact.remove(p)
 # Object/table contacts keep their reconstructed parameters; movable hand-object pairs use high-friction contact tuning.
 for h in handgeom:
  for o in objects:
   bid=int(m.geom_bodyid[m.geom(o).id]);movable=int(m.body_dofnum[bid])>0
   if movable:ET.SubElement(contact,'pair',geom1=h,geom2=o,condim='6',friction='1 1 .1 0 0',solref='.01 1',solimp='.998 .998 .001 .5 2')
 option=root.find('option');option.set('noslip_iterations','0');option.set('impratio','1')
 tree.write(path,encoding='unicode');check=mujoco.MjModel.from_xml_path(str(path));assert check.opt.noslip_iterations==0 and check.opt.impratio==1
