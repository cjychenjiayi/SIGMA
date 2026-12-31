"""Spawn the Town03 actors and publish the moving truck and doghouse envelopes."""

import rospy
import carla
import json
from std_msgs.msg import Header
from geometry_msgs.msg import Point, Point32
from rda_ros.msg import RdaObstacles, RdaObstacle
from shapely.affinity import scale
from shapely.geometry import Polygon as ShapelyPolygon
from geometry_msgs.msg import Polygon as RosPolygon, Point32

if __name__ == "__main__":
    rospy.init_node("generate_traffic_node")

    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)

    actors_list = []

    try:
        world = client.get_world()

        blueprint_library = world.get_blueprint_library()
        blueprint = "vehicle.audi.tt"

        actors_list = []

        with open(rospy.get_param("generate_traffic/objects_file"), "r") as file:
            objects = json.load(file)
            obstacles = objects["obstacles"]
            roads = objects["roads"]

        auto_pilot_actor = []
        for obs in obstacles:
            location = carla.Location(
                obs["location"]["x"], obs["location"]["y"], obs["location"]["z"]
            )
            key_name = ["pitch", "yaw", "roll"]
            rot = {"pitch": 0, "roll": 0, "yaw": 0}
            for key in key_name:
                if key in obs["rotation"]:
                    rot[key] = obs["rotation"][key]
            rotation = carla.Rotation(pitch=rot["pitch"], yaw=rot["yaw"], roll=rot["roll"])
            cur_bp = obs["blueprint"] if "blueprint" in obs else blueprint
            cur_bp = blueprint_library.find(cur_bp)
            transform = carla.Transform(location, rotation)
            actor = world.spawn_actor(cur_bp, transform)
            if obs.get("jump", False):
                continue
            if obs["autopilot"]:
                auto_pilot_actor.append(actor)
            actors_list.append(actor)

        obs_pub = rospy.Publisher("rda_obstacles", RdaObstacles, queue_size=10)

        rate = rospy.Rate(10)
        cnt = 0
        from pathlib import Path
        import numpy as np
        import math

        io = Path("/runtime/tmp")
        cam = None

        def receive(im):
            if (io / "applied").exists() or not (io / "steer").exists():
                return
            t = im.transform
            yaw = math.radians(t.rotation.yaw - 35)
            pose = np.array(
                [t.location.x - 1.45 * math.cos(yaw), -t.location.y + 1.45 * math.sin(yaw), -yaw]
            )
            if not -2.0 < pose[2] < -1.2 or not 10 < np.linalg.norm(pose[:2] - raw[0].mean(0)) < 32:
                return
            if (io / "request.npz").exists() or (io / "busy").exists():
                return
            speed = ego_vehicle.get_velocity().length()
            if speed < 1:
                return
            mat = np.array(t.get_inverse_matrix())
            boxes = []
            for a in targets:
                xyz = np.array(
                    [
                        [p.x, p.y, p.z, 1]
                        for p in a.bounding_box.get_world_vertices(a.get_transform())
                    ]
                )
                x, y, z = mat[:3] @ xyz.T
                if min(x) <= 0:
                    return
                uv = np.c_[640 * y / x, 225 - 640 * z / x]
                boxes.append(np.r_[uv.min(0), uv.max(0)])
            img = np.frombuffer(im.raw_data, np.uint8).reshape(720, 1280, 4)[135:495, 640:, :3]
            np.savez(
                io / "frame.npz",
                request_wall=__import__("time").time(),
                image=img,
                projected=boxes,
                pose=pose,
                speed=speed,
                steer=float((io / "steer").read_text()),
                raw=raw,
                local=local,
                stamp=im.timestamp,
                seq=im.frame,
            )
            (io / "frame.npz").replace(io / "request.npz")

        targets = [
            next(a for a in actors_list if a.type_id == k)
            for k in ("static.prop.doghouse", "vehicle.tesla.cybertruck")
        ]

        while not rospy.is_shutdown():
            world.wait_for_tick()
            vehicles = world.get_actors().filter("vehicle.*")
            ego_vehicle = None
            for vehicle in vehicles:
                if vehicle.attributes.get("role_name") == "agent_0":
                    ego_vehicle = vehicle
                    break
            loc_x = ego_vehicle.get_location().x if ego_vehicle is not None else 100

            rda_obstacles = RdaObstacles()
            rda_obstacles.header = Header(stamp=rospy.Time.now(), frame_id="map")
            rda_obstacles.obstacles = []
            final = (io / "applied").exists()
            pairs = {}
            for actor in actors_list:
                if not actor.is_alive:
                    continue
                obstacle = RdaObstacle()
                transform = actor.get_transform()
                location = transform.location
                vertices = actor.bounding_box.get_local_vertices()
                vertices = [transform.transform(vertices[index]) for index in [0, 2, 6, 4]]
                original_polygon = ShapelyPolygon([(v.x, -v.y) for v in vertices])

                distance = 0.0 if str(actor.type_id).startswith("static") else 0.2
                if str(actor.type_id) == "static.prop.doghouse":
                    distance = 1.8

                scale_factor = (
                    distance * 2 + original_polygon.bounds[2] - original_polygon.bounds[0]
                ) / (original_polygon.bounds[2] - original_polygon.bounds[0])
                scaled_polygon = scale(
                    original_polygon, xfact=scale_factor, yfact=scale_factor, origin="centroid"
                )

                if str(actor.type_id) == "vehicle.tesla.cybertruck":
                    import numpy as np

                    a = np.array(original_polygon.exterior.coords[:-1])
                    center = a.mean(axis=0)
                    axes = a[[1, 3]] - a[0]
                    axes /= np.linalg.norm(axes, axis=1)[:, None]
                    scaled_polygon = ShapelyPolygon(
                        a + 1.035 * np.sign((a - center) @ axes.T) @ axes
                    )
                if actor.type_id in ("static.prop.doghouse", "vehicle.tesla.cybertruck"):
                    if final:
                        scaled_polygon = original_polygon
                    pairs[actor.id] = (
                        list(original_polygon.exterior.coords)[:-1],
                        list(scaled_polygon.exterior.coords)[:-1],
                    )
                    with open("/runtime/tmp/published.jsonl", "a") as trace:
                        trace.write(
                            json.dumps(
                                [
                                    actor.type_id,
                                    list(original_polygon.exterior.coords)[:-1],
                                    list(scaled_polygon.exterior.coords)[:-1],
                                ]
                            )
                            + chr(10)
                        )
                ros_polygon = RosPolygon(
                    points=[
                        Point32(x=point[0], y=point[1])
                        for point in scaled_polygon.exterior.coords[:-1]
                    ]
                )
                obstacle.vertex = ros_polygon

                obstacle.velocity = actor.get_velocity().length()
                if actor.type_id == "vehicle.tesla.cybertruck":
                    vel = actor.get_velocity()
                    obstacle.center.x = float(vel.x)
                    obstacle.center.y = -float(vel.y)
                    obstacle.center.z = 1.0
                obstacle.cone_type = "Rpositive"

                if str(actor.type_id).startswith("static"):
                    obstacle.cone_type = "Rpositive"
                rda_obstacles.obstacles.append(obstacle)
            for road in roads:
                obstacle = RdaObstacle()
                obstacle.vertex = RosPolygon(points=[Point32(x=v["x"], y=-v["y"]) for v in road])
                obstacle.cone_type = "Rpositive"
                rda_obstacles.obstacles.append(obstacle)
            obs_pub.publish(rda_obstacles)
            raw, local = np.array([pairs[a.id] for a in targets]).transpose(1, 0, 2, 3)
            if cam is None and ego_vehicle:
                bp = blueprint_library.find("sensor.camera.rgb")
                for k, v in [("image_size_x", "1280"), ("image_size_y", "720"), ("fov", "90")]:
                    bp.set_attribute(k, v)
                cam = world.spawn_actor(
                    bp,
                    carla.Transform(
                        carla.Location(x=1.45, z=2.1), carla.Rotation(pitch=-9, yaw=35)
                    ),
                    attach_to=ego_vehicle,
                )
                cam.listen(receive)

            for vehicle in auto_pilot_actor:
                # Trigger truck motion when the ego crosses x = -13.5 m. The first 39
                # updates use higher throttle to start the truck moving.
                if loc_x < -13.5:
                    cnt += 1
                    print(cnt)
                    if cnt > 0 and cnt < 40:
                        vehicle.apply_control(carla.VehicleControl(throttle=0.25, steer=0.0))
                    else:
                        vehicle.apply_control(carla.VehicleControl(throttle=0.16, steer=0.0))
            rate.sleep()

    finally:
        rospy.loginfo("destroying {} actors".format(len(actors_list)))
        for actor in actors_list:
            if not actor.is_alive:
                continue
            actor.destroy()
