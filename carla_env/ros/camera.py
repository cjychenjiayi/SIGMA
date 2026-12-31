"""Record camera frames and ROS state using the simulation stamp as the join key."""

import time
import rospy
import numpy as np
import json
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from PIL import Image as Img
from pathlib import Path

dest = Path("/runtime/tmp/movie")
dest.mkdir(exist_ok=True)
rospy.init_node("movie_capture", anonymous=True)
from carla_msgs.msg import CarlaCollisionEvent

collisions = open(dest / "collisions.jsonl", "w", buffering=1)
collision_sub = rospy.Subscriber(
    "/carla/agent_0/collision",
    CarlaCollisionEvent,
    lambda m: print(json.dumps([m.header.stamp.to_sec(), m.other_actor_id]), file=collisions),
)
f = open(dest / "pose.jsonl", "w", buffering=1)


def pose(m):
    """Record the pose of the ego vehicle."""
    with open(dest / "clock.jsonl", "a") as clock:
        print(json.dumps([m.header.stamp.to_sec(), time.time()]), file=clock)
    global latest
    latest = m.header.stamp.to_sec()
    p = m.pose.pose.position
    v = m.twist.twist.linear
    f.write(json.dumps([m.header.stamp.to_sec(), p.x, p.y, v.x, v.y]) + "\n")


def capture(m, k):
    """Store the original sensor timestamp so rendering can align both cameras."""
    a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
    # Pillow expects RGB. Reverse channels only for BGR input from the bridge.
    if m.encoding.startswith("bgr"):
        a = a[:, :, ::-1]
    Img.fromarray(a.copy()).save(dest / ("%s-%.6f.jpg" % (k, m.header.stamp.to_sec())), quality=92)


rospy.Subscriber("/carla/agent_0/odometry", Odometry, pose, queue_size=100)
subs = [
    rospy.Subscriber(
        "/carla/agent_0/rgb_" + k + "/image", Image, capture, k, queue_size=2, buff_size=16000000
    )
    for k in ["front", "view"]
]
import carla
import os
import time
from rda_ros.msg import RdaObstacles
from nav_msgs.msg import Path as RosPath

town = os.environ["SCENARIO_TOWN"]
straight = town == "Town06"


def obs(m, f):
    f.write(
        json.dumps(
            [m.header.stamp.to_sec(), [[[p.x, p.y] for p in o.vertex.points] for o in m.obstacles]]
        )
        + "\n"
    )


def route(m, f):
    """Associate each reference update with the latest odometry stamp."""
    f.write(
        json.dumps(
            [globals().get("latest", 0), [[p.pose.position.x, p.pose.position.y] for p in m.poses]]
        )
        + "\n"
    )


for topic in ["rda_obstacles", "real_obstacles"] if straight else ["rda_obstacles"]:
    subs.append(
        rospy.Subscriber(
            "/" + topic,
            RdaObstacles,
            obs,
            open(dest / (topic + ".jsonl"), "w", buffering=1),
            queue_size=20,
        )
    )
subs.append(
    rospy.Subscriber(
        "/rda_ref_path", RosPath, route, open(dest / "route.jsonl", "w", buffering=1), queue_size=3
    )
)
client = carla.Client("localhost", 2000)
client.set_timeout(6.0)
while True:
    try:
        w = client.get_world()
        ego = next(
            a
            for a in w.get_actors().filter("vehicle.*")
            if a.attributes.get("role_name") == "agent_0"
        )
        break
    except (StopIteration, RuntimeError):
        time.sleep(0.2)
import sys
from zoom_camera import ZoomCamera

zoom = ZoomCamera(w, ego, dest, straight)
print("zoom ready", zoom.camera.id, zoom.fov, flush=True)
if not straight:
    rawlog = open(dest / "actors.jsonl", "w", buffering=1)

    def record(snap):
        """Convert CARLA world vertices to ROS map coordinates by reversing the y axis."""
        out = []
        for a in w.get_actors():
            if a.id == ego.id or not (
                a.type_id.startswith("vehicle.") or a.type_id == "static.prop.doghouse"
            ):
                continue
            state = snap.find(a.id)
            if state is None:
                continue
            vs = a.bounding_box.get_world_vertices(state.get_transform())
            out.append([a.type_id, [[vs[i].x, -vs[i].y] for i in [0, 2, 6, 4]]])
        rawlog.write(json.dumps([snap.timestamp.elapsed_seconds, out]) + "\n")

    w.on_tick(record)
rospy.spin()
