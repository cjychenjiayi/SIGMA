"""Town04-1 camera model shared by the detector and the online service."""

import numpy as np


def project(target, pose, front, height=0.4):
    """Project a map point at a height above the road, ignoring suspension motion."""
    x, y, yaw = pose
    dx, dy = target - [x, y]
    mount = front["spawn_point"]
    pitch = np.deg2rad(mount["pitch"])
    forward = dx * np.cos(yaw) + dy * np.sin(yaw) - mount["x"]
    right = dx * np.sin(yaw) - dy * np.cos(yaw)
    down = mount["z"] - height
    depth = forward * np.cos(pitch) + down * np.sin(pitch)
    if not 2 < depth < 35:
        return None
    vertical = down * np.cos(pitch) - forward * np.sin(pitch)
    cx, cy = front["image_size_x"] / 2, front["image_size_y"] / 2
    f = cx / np.tan(np.deg2rad(front["fov"] / 2))
    return [cx + f * right / depth, cy + f * vertical / depth]


def front_camera(config):
    return next(s for s in config["objects"][0]["sensors"] if s["id"] == "rgb_front")
