"""Runs in ROS Noetic. Only the controller thread may change an RDA reference."""

import time
import json
import math
from pathlib import Path
import numpy as np
import rospy
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from rda_ros.msg import RdaObstacles
from std_msgs.msg import Float32MultiArray
import message_filters
from lead import available_seconds

ROOT = Path("/runtime/online")
# Object indices follow the Town06 traffic manifest. Lane primitives are the
# original map waypoints; the decision whether to invoke one is made online.
GROUPS = ((8, 9), (10, 5))


def log(**event):
    with (ROOT / "controller.jsonl").open("a") as f:
        print(json.dumps(dict(wall=time.time(), sim=rospy.get_time(), **event)), file=f)


class Service:
    def __init__(self, node):
        self.node = node
        self.done = set()
        self.pending = None
        self.next_frame = 0
        self.seq = 0
        self.raw = self.inflated = self.camera = None
        self.subs = [
            rospy.Subscriber(topic, RdaObstacles, self.boxes, name, queue_size=1)
            for topic, name in [
                ("/rda_obstacles", "raw"),
                ("/real_obstacles", "inflated"),
            ]
        ]
        self.sync = message_filters.TimeSynchronizer(
            [
                message_filters.Subscriber(
                    "/carla/agent_0/rgb_front/image", Image, buff_size=8000000
                ),
                message_filters.Subscriber("/carla/agent_0/odometry", Odometry),
            ],
            10,
        )
        self.sync.registerCallback(self.capture)

    def boxes(self, msg, name):
        polys = np.array([[(p.x, p.y) for p in o.vertex.points] for o in msg.obstacles])
        setattr(self, name, (msg.header.stamp.to_sec(), polys))

    def capture(self, im, od):
        """Keep the camera exposure and synchronized odometry together for the next request."""
        p = od.pose.pose
        q = p.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.camera = (
            im,
            [p.position.x, p.position.y, yaw],
            abs(od.twist.twist.linear.x),
        )

    def step(self):
        """Validate any outstanding reply before changing the live RDA reference."""
        now = rospy.get_time()
        n = self.node
        x = float(n.robot_state[0, 0])
        if self.pending:
            seq, stamp, group, centers = self.pending
            path = ROOT / "reply.json"
            if now - stamp > 2.5:
                log(event="expired", seq=seq, x=x)
                self.pending = None
            elif path.exists():
                msg = json.loads(path.read_text())
                path.unlink()
                if msg["seq"] != seq:
                    return 0
                self.pending = None
                ids = msg["ids"]
                log(event="receipt", seq=seq, x=x, age=now - stamp)
                if not msg["accept"] or not ids or not set(ids) <= set(GROUPS[group]):
                    return 0
                if not np.isfinite(msg["gain"]) or msg["gain"] <= 0 or msg["valid"] != 32:
                    log(event="invalid", seq=seq, x=x)
                    return 0
                if (
                    min(centers[i, 0] for i in GROUPS[group]) - x < 9
                    or not n.obstacle_bound_update.get_num_connections()
                ):
                    log(event="late_or_disconnected", seq=seq, x=x)
                    return 0
                resolved = np.asarray(msg["corrections"])
                if resolved.shape != centers[ids].shape or not np.allclose(
                    resolved, centers[ids], atol=0.05
                ):
                    log(event="mismatch", seq=seq, x=x)
                    return 0
                stamp_boxes, boxes = self.raw
                if now - stamp_boxes > 0.35:
                    log(event="stale_geometry", seq=seq, x=x)
                    return 0
                ref = np.asarray(n.ref_path_list).reshape(len(n.ref_path_list), -1)
                lead = available_seconds(x, n.actual_speed, ref, boxes)
                # Recheck time to the obstacle at the current speed before changing lanes.
                if lead < 3.5:
                    log(event="insufficient_lead", seq=seq, x=x, lead=lead)
                    return 0
                delta = msg["tree"]["delta"]
                if delta not in (-1, 1):
                    return 0
                if group == 0:
                    n.ref_path_list = n.lane_change(2, delta, 4, start_index=44)
                    n.ref_path_list = n.lane_change(2 + delta, -delta, 2, start_index=54)
                else:
                    n.ref_path_list = n.lane_change(2, delta, 4, start_index=73)
                n.rda_opt.update_ref_path(n.ref_path_list)
                # Simulation service supplies the matched CARLA centers. The original
                # ROS traffic node resolves each target to its final envelope.
                # ROS and CARLA use opposite signs for the lateral axis.
                coords = np.asarray(msg["corrections"]) * [1, -1]
                n.obstacle_bound_update.publish(Float32MultiArray(data=coords.ravel().tolist()))
                self.done.add(group)
                log(
                    event="apply",
                    delta=delta,
                    lead=lead,
                    seq=seq,
                    x=x,
                    group=group,
                    ids=ids,
                    age=now - stamp,
                    gain=msg["gain"],
                    ref_y=float(n.ref_path_list[48 if group == 0 else 77][1, 0]),
                )
                return 1
            else:
                return 0
        if (
            now < self.next_frame
            or self.camera is None
            or self.raw is None
            or self.inflated is None
        ):
            return 0
        im, pose, speed = self.camera
        stamp = im.header.stamp.to_sec()
        rt, raw = self.raw
        lt, local = self.inflated
        if (
            max(abs(stamp - t) for t in [rt, lt, now]) > 0.35
            or raw.shape != (13, 4, 2)
            or local.shape != raw.shape
        ):
            return 0
        centers = raw.mean(1)
        for group, ids in enumerate(GROUPS):
            distance = min(centers[i, 0] - pose[0] for i in ids)
            if group in self.done or not 12 < distance < 63 or speed < 1:
                continue
            self.seq += 1
            pixels = np.frombuffer(im.data, dtype=np.uint8).reshape(im.height, im.width, -1)[
                :, :, :3
            ]
            if im.encoding.startswith("rgb"):
                pixels = pixels[:, :, ::-1]
            tmp = ROOT / "camera.npz"
            np.savez(
                tmp,
                seq=self.seq,
                group=group,
                ids=ids,
                image=pixels,
                pose=pose,
                speed=speed,
                steer=getattr(n, "online_steer", 0.0),
                raw=raw,
                local=local,
                stamp=stamp,
                ref=np.array(n.ref_path_list).reshape(len(n.ref_path_list), -1)[:, :2],
            )
            tmp.replace(ROOT / "request.npz")
            self.pending = (self.seq, stamp, group, centers)
            self.next_frame = now + 0.35
            log(event="frame", seq=self.seq, group=group, x=x, speed=speed, stamp=stamp)
            break
        return 0


def tick(node):
    if not hasattr(node, "online_service"):
        node.online_service = Service(node)
    return node.online_service.step()
