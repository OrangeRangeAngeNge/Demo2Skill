"""Input: scene XML and referenced assets. Output: a fresh model from a reusable compiled binary."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET
import fcntl
import mujoco


def load_model(path):
    path = Path(path).resolve()
    if path.suffix == '.mjb':
        return mujoco.MjModel.from_binary_path(str(path))
    root = ET.parse(path).getroot()
    # Includes may inherit compiler directories; leave their resolution to MuJoCo.
    if root.findall('.//include'):
        return mujoco.MjModel.from_xml_path(str(path))
    compiler = root.find('compiler')
    attrs = {} if compiler is None else compiler.attrib
    dependencies = []
    for node in root.iter():
        if not node.get('file'):
            continue
        directory = attrs.get('meshdir' if node.tag == 'mesh' else 'texturedir', attrs.get('assetdir', ''))
        asset = (path.parent / directory / node.get('file')).resolve()
        stat = asset.stat()
        dependencies.append((str(asset), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    key = hashlib.sha256(path.read_bytes() + json.dumps(
        [str(path), mujoco.__version__, dependencies], sort_keys=True).encode()).hexdigest()
    cache = Path(os.environ.get('EGO2SKILL_MODEL_CACHE', Path.home()/'.cache/ego2skill/models'))
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / (key + '.mjb')
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if binary.exists():
            try:
                return mujoco.MjModel.from_binary_path(str(binary))
            except ValueError:
                binary.unlink()
        model = mujoco.MjModel.from_xml_path(str(path))
        fd, temporary = tempfile.mkstemp(dir=cache, suffix='.mjb')
        os.close(fd)
        try:
            mujoco.mj_saveModel(model, temporary, None)
            os.replace(temporary, binary)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return model
