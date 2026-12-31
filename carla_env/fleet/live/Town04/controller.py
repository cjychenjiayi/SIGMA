"""EARN layouts on ROS odometry and the same receding-horizon RDA as Town06."""

import json, math, os
from pathlib import Path
import carla, numpy as np, rospy
from core import rda_core, rda_obs_tuple

root = Path("/runtime")
layout = json.loads((root / "layout.json").read_text())
park = os.environ["LAYOUT"] == "1"
branch = os.environ["BRANCH"]
client = carla.Client("localhost", 2000)
client.set_timeout(10)
world = client.get_world()
road = world.get_map()
node = rda_core()
ref = np.asarray(layout["ref"])
ref = ref[np.r_[True, np.linalg.norm(np.diff(ref, axis=0), axis=1) > 0.01]]
# Extend the terminal tangent beyond the timing line so RDA can plan across it.
ref = np.vstack(
    [
        ref,
        ref[-1]
        + np.arange(1, 9)[:, None] * (ref[-1] - ref[-2]) / np.linalg.norm(ref[-1] - ref[-2]),
    ]
)
if park:
    # Route around the row of parked cars. Keep the same lane anchors in both modes.
    y = ref[:, 1]
    blend = lambda t: 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))
    ref[:, 0] -= 2.65 * blend((y - 48) / 21) * (1 - blend((y - 92) / 24))
yaw = np.unwrap(np.arctan2(np.gradient(ref[:, 1]), np.gradient(ref[:, 0])))
node.ref_path_list = [v[:, None] for v in np.column_stack([ref, yaw])]
node.rda_opt.update_ref_path(node.ref_path_list)
boxes = []
for kind, (x, y, h) in layout["obs"]:
    loc = carla.Location(x, -y, 0)
    loc.z = road.get_waypoint(loc).transform.location.z + 0.35
    tr = carla.Transform(loc, carla.Rotation(yaw=-math.degrees(h)))
    blueprint = world.get_blueprint_library().find(kind)
    if park and blueprint.has_attribute("color"):
        blueprint.set_attribute("color", "48,64,97")
    actor = world.spawn_actor(blueprint, tr)
    actor.set_simulate_physics(False)
    tr.location.z -= 0.35 - (0.03 if kind.startswith("static.") else 0.014)
    actor.set_transform(tr)
    # Convert CARLA vertices to counterclockwise map polygons.
    p = np.array([[v.x, -v.y] for v in actor.bounding_box.get_world_vertices(tr)])[::2]
    u = p - p.mean(0)
    boxes.append(p[np.argsort(np.arctan2(u[:, 1], u[:, 0]))])
raw = np.array(boxes)
(root / "boxes.json").write_text(json.dumps(raw.tolist()))
rospy.sleep(1)
rate = rospy.Rate(10)
log = open(root / "control.jsonl", "w", buffering=1)
hits = root / "tmp/movie/collisions.jsonl"
updates = []
start = rospy.get_time()
# Restore the speed loop from the archived map04 tracker. RDA still chooses
# the target speed and steering. Twist longitudinal units equal 10 * throttle.
integral = 0.28
last_stamp = None
while not rospy.is_shutdown():
    state = node.odom_robot_state
    if state is None or not hits.exists():
        rate.sleep()
        continue
    x, y, h = state.ravel()
    stamp = rospy.get_time()
    reached = y >= 188.8 if park else (x < 210 and y >= 161.6 and node.rda_opt.cur_index > 200)
    if reached or hits.stat().st_size or stamp - start > 85:
        break
    polygons = raw.copy()
    if park:
        if branch == "assisted" and not updates and (root / "reply.json").exists():
            reply = json.loads((root / "reply.json").read_text())
            if reply["confirmed"] and 0 <= stamp - reply["stamp"] < 2.5 and y < 53:
                updates.append(stamp)
        if not updates:
            p = raw[-1]
            axes = np.diff(p[:3], axis=0)
            axes /= np.linalg.norm(axes, axis=1)[:, None]
            polygons[-1] += 0.513 * np.sign((p - p.mean(0)) @ axes.T) @ axes
    # The parking strip ends at the curb. Use a local segment so vertex sorting
    # retains it in the RDA obstacle set, even on this long straight road.
    if park and y < 104:
        curb = np.array([[414.5, y - 4], [415.5, y - 4], [415.5, y + 12], [414.5, y + 12]])
        polygons = np.concatenate([polygons, [curb]])
    obs = [rda_obs_tuple(None, None, p.T, "Rpositive", 0.0) for p in polygons]
    control, info = node.rda_opt.control(state, node.ref_speed, obs)
    node.ref_path_pub.publish(node.convert_to_path(node.ref_path_list, "map"))
    # The stock bridge maps linear.x to throttle, not to speed. Close the speed loop.
    cmd = control.copy()
    if park:
        error = control[0, 0] - abs(node.actual_speed)
        dt = 0.1 if last_stamp is None else stamp - last_stamp
        last_stamp = stamp
        integral = np.clip(integral + error * dt, -1.0, 1.0)
        throttle = 0.18 + 0.48 * error + 0.20 * integral
        # Keep the existing ROS bridge cap and do not request reverse.
        cmd[0, 0] = np.clip(10.0 * throttle, 0.0, 6.0)
    else:
        cmd[0, 0] = np.clip(1.5 + 3.0 * (control[0, 0] - abs(node.actual_speed)), 0.0, 6.0)
    node.vel_pub.publish(node.convert_to_twist(cmd))
    print(
        json.dumps(
            [
                stamp,
                x,
                y,
                h,
                node.rda_opt.cur_index,
                *control.ravel(),
                cmd[0, 0],
                len(obs),
                bool(updates),
            ]
        ),
        file=log,
    )
    rate.sleep()
node.vel_pub.publish(node.convert_to_twist(np.zeros((2, 1))))
rospy.sleep(0.3)
(root / "summary.json").write_text(
    json.dumps(
        dict(
            checkpoint_reached=bool(reached),
            final_xy=[x, y],
            updates=updates,
            collisions=[json.loads(l) for l in hits.read_text().splitlines()],
        )
    )
)
