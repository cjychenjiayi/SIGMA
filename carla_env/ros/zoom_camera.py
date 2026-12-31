"""A vehicle-mounted CARLA telephoto camera for the two decision demos."""

import json
import math
from pathlib import Path
import carla
import numpy as np
from PIL import Image


class ZoomCamera:
    """Use the registered world positions of the detector's selected boxes."""

    def __init__(self, world, ego, directory, straight, width=1280):
        self.ego = ego
        self.dir = Path(directory)
        self.request = Path("/runtime/online/aim.json" if straight else "/runtime/tmp/aim.json")
        self.mount = carla.Location(z=2) if straight else carla.Location(x=1.45, z=2.1)
        # Horizontal field of view in degrees. The turn needs a wider view of both targets.
        self.fov = 20 if straight else 32
        self.aim = None
        self.log = open(self.dir / "zoom.jsonl", "w", buffering=1)
        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        for key, val in dict(
            image_size_x=width,
            image_size_y=width * 9 // 16,
            fov=self.fov,
            role_name="zoom",
            motion_blur_intensity=0,
        ).items():
            bp.set_attribute(key, str(val))
        self.camera = world.spawn_actor(bp, carla.Transform(self.mount), attach_to=ego)
        self.camera.listen(self.receive)
        self.tick = world.on_tick(self.track)

    def track(self, snapshot):
        """Update the camera bearing from the latest ego transform and pending targets."""
        if not self.request.exists():
            return
        req = json.loads(self.request.read_text())
        if snapshot.timestamp.elapsed_seconds - req["stamp"] > 2.6:
            return
        state = snapshot.find(self.ego.id)
        if state is None:
            return
        # Recompute bearing at the current ego pose, compensating for motion.
        transform = state.get_transform()
        inv = np.array(transform.get_inverse_matrix())
        rays = []
        for x, y in req["xy"]:
            a, b, c = (inv @ np.array([x, -y, 0.8, 1]))[:3] - [
                self.mount.x,
                self.mount.y,
                self.mount.z,
            ]
            rays.append([math.atan2(b, a), math.atan2(c, math.hypot(a, b))])
        yaw, pitch = np.degrees(np.mean(rays, axis=0))
        rotation = carla.Rotation(yaw=float(yaw), pitch=float(pitch))
        self.camera.set_transform(carla.Transform(self.mount, rotation))
        self.aim = req

    def receive(self, im):
        req = self.aim
        if req is None or not 0 < im.timestamp - req["stamp"] <= 2.7:
            return
        # Check the actual rendered pose. Discard frames still facing the old target.
        inv = np.asarray(im.transform.get_inverse_matrix())
        uv = []
        focal = im.width / 2 / math.tan(math.radians(self.fov / 2))
        for x, y in req["xy"]:
            a, b, c, _ = inv @ np.array([x, -y, 0.8, 1])
            if a <= 0:
                return
            uv.append([im.width / 2 + focal * b / a, im.height / 2 - focal * c / a])
        if any(not (0 < u < im.width and 0 < v < im.height) for u, v in uv):
            return
        # Save only frames whose target centroid lies within 14% of the image width
        # on either side of the optical axis.
        if abs(np.mean(uv, axis=0)[0] - im.width / 2) > im.width * 0.14:
            return
        path = self.dir / f"zoom-{req['seq']}-{im.frame}.jpg"
        a = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)
        Image.fromarray(a[:, :, :3][:, :, ::-1].copy()).save(path, quality=97, subsampling=0)
        record = dict(
            req,
            exposure=im.timestamp,
            frame=im.frame,
            file=path.name,
            fov=self.fov,
            camera=im.transform.get_matrix(),
            targets_uv=uv,
        )
        self.log.write(json.dumps(record) + "\n")
