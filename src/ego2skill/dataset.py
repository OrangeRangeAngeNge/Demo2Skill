from pathlib import Path
import hashlib, json
import cv2, numpy as np


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def inspect(video, run):
    video = Path(video).resolve()
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if count < 2 or fps <= 0:
        raise ValueError("Invalid video")
    indices = np.unique(np.linspace(0, count - 1, 12).round().astype(int))
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Cannot decode input frame")
        file = run / f"frame_{i:05d}.jpg"
        cv2.imwrite(str(file), frame)
        frames.append(
            dict(index=int(i), seconds=float(i / fps), file=str(file.resolve()))
        )
    cap.release()
    # Bounded reads also work on remote mounts that reject large read buffers.
    digest = hashlib.sha256()
    with video.open("rb", buffering=0) as source:
        while block := source.read(65536):
            digest.update(block)
    info = dict(
        video=str(video),
        sha256=digest.hexdigest(),
        frames=count,
        fps=fps,
        width=width,
        height=height,
        duration_s=count / fps,
        keyframes=frames,
        annotations=None,
        mode="video",
    )
    dump(run / "input.json", info)
    return info
