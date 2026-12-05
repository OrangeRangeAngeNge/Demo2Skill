"""Render actual saved states: source-clock comparison video, 3-view keyframes, and exact replay."""
from pathlib import Path
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
from .io import read, write
from .physics import replay
from .observe import view_size


def _auto_oblique_camera(m, d, object_names):
    pts = []
    for name in object_names:
        try:
            bid = m.body(name).id
            pts.append(d.xpos[bid].copy())
        except KeyError:
            pass
    if not pts:
        pts = [np.array([0.0, 0.0, 0.05])]
    arr = np.asarray(pts)
    center = arr.mean(axis=0)
    span = float(np.linalg.norm(arr.max(axis=0) - arr.min(axis=0)))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = center
    cam.distance = max(0.32, min(0.85, span * 2.2 + 0.25))
    cam.azimuth = 135.0
    cam.elevation = -30.0
    return cam


def _label(img, text):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (15, 15, 15), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def video(output, source, camera="ego", width=640, height=480, context=None, *,
          render_video=True, check_replay=True, num_keyframes=8):
    out = Path(output); report = read(out / "result.json")
    m = mujoco.MjModel.from_binary_path(str(out / "scene.mjb")); d = mujoco.MjData(m)
    m.camera(camera)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError("Cannot open source video")
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_src = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width, height = view_size(m, width, height)
    paths = [out / "simulation.mp4", out / "comparison.mp4"]
    kf_path = out / "keyframes.jpg"
    use_exact = bool(context and context.get("calibration_video_sha256"))

    def read_src(src_t):
        idx = min(max(0, int(round(src_t * source_fps))), n_src - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, bgr = cap.read()
        if not ok:
            raise OSError(f"Cannot read source frame {idx}")
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (width, height)), idx

    try:
        with np.load(out / "trajectory.npz") as archive:
            data = {key: archive[key] for key in archive.files}
        spec = int(data["state_spec"])
        ptimes = data.get("program_time", data["source_time"])
        stimes = data["source_time"]
        mujoco.mj_setState(m, d, data["state"][0], spec); mujoco.mj_forward(m, d)
        oblique = _auto_oblique_camera(m, d, list(data.get("objects", [])))

        with mujoco.Renderer(m, width=width, height=height) as renderer:
            # Always render crisp 3-view keyframes contact sheet (Source | Sim Ego | Sim Oblique 3D)
            kf_indices = np.linspace(0, len(data["time"]) - 1, min(num_keyframes, len(data["time"]))).astype(int)
            rows_img = []
            for i in kf_indices:
                mujoco.mj_setState(m, d, data["state"][i], spec); mujoco.mj_forward(m, d)
                original, sfi = read_src(float(stimes[i]))
                renderer.update_scene(d, camera=camera)
                if use_exact:
                    from .camera import exact, configure
                    configure(renderer, exact(context, sfi), width, height)
                sim_ego = renderer.render()
                renderer.update_scene(d, camera=oblique)
                sim_obl = renderer.render()
                rows_img.append(np.concatenate([
                    _label(original, f"SOURCE f={sfi} t={stimes[i]:.2f}s"),
                    _label(sim_ego, f"SIM ego t={ptimes[i]:.2f}s"),
                    _label(sim_obl, "SIM 3D oblique"),
                ], axis=1))
            cv2.imwrite(str(kf_path), cv2.cvtColor(np.concatenate(rows_img, axis=0), cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

            if render_video:
                with imageio.get_writer(paths[0], fps=report["fps"], codec="libx264", macro_block_size=1) as native, \
                     imageio.get_writer(paths[1], fps=report["fps"], codec="libx264", macro_block_size=1) as comparison:
                    times = np.arange(0, data["time"][-1] + 1e-9, 1 / report["fps"])
                    indices = np.minimum(np.searchsorted(data["time"], times), len(data["time"]) - 1)
                    source_indices = []
                    for i in indices:
                        from .budget import charge
                        charge(context or {})
                        mujoco.mj_setState(m, d, data["state"][i], spec); mujoco.mj_forward(m, d)
                        original, sfi = read_src(float(stimes[i]))
                        renderer.update_scene(d, camera=camera)
                        if use_exact:
                            from .camera import exact, configure
                            configure(renderer, exact(context, sfi), width, height)
                        frame = renderer.render(); native.append_data(frame)
                        renderer.update_scene(d, camera=oblique)
                        obl = renderer.render()
                        comparison.append_data(np.concatenate([original, frame, obl], axis=1))
                        source_indices.append(sfi)
                    write(out / "time_map.json", dict(
                        simulation_time=times.tolist(), state_rows=indices.tolist(),
                        source_frame_indices=source_indices, program_time=ptimes[indices].tolist(),
                        source_time=stimes[indices].tolist(), source_time_mapping=report.get("source_time_mapping", "recorded"),
                    ))
    finally:
        cap.release()
    check = replay(out, context=context) if check_replay else dict(passed=None, skipped=True)
    result = dict(
        report,
        camera_mode="source_calibrated" if use_exact else "native_static_not_source_aligned",
        replay=check, keyframes=str(kf_path),
        simulation=str(paths[0]) if render_video else None,
        comparison=str(paths[1]) if render_video else None,
    )
    write(out / "result.json", result)
    return result
