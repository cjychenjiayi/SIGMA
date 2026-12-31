"""Publish both inflated and nominal highway boxes and resolve confirmed targets."""

import rospy
import carla
import json
from std_msgs.msg import Header
from geometry_msgs.msg import Point, Point32
from rda_ros.msg import RdaObstacles, RdaObstacle
from shapely.affinity import scale
from shapely.geometry import Polygon as ShapelyPolygon
from geometry_msgs.msg import Polygon as RosPolygon, Point32
import math
import copy
from std_msgs.msg import Float32MultiArray


def rotate_point(x, y, yaw):
    yaw_rad = math.radians(int(yaw))
    x_new = x * math.cos(yaw_rad) - y * math.sin(yaw_rad)
    y_new = x * math.sin(yaw_rad) + y * math.cos(yaw_rad)
    x_new = round(x_new, 2)
    y_new = round(y_new, 2)
    return x_new, y_new


last_msg = None


def call_back_update(msg):
    global last_msg
    print(msg)
    last_msg = msg


# Match corrected obstacle centers in map coordinates with a 1.5 m tolerance.
def check_exist(coordinates, loc):
    for coord in coordinates:
        print(coord, loc, ((loc[0] - coord[0]) ** 2 + (loc[1] - coord[1]) ** 2) ** 0.5)
        if ((loc[0] - coord[0]) ** 2 + (loc[1] - coord[1]) ** 2) ** 0.5 < 1.5:
            return True
    return False


if __name__ == "__main__":
    rospy.init_node("generate_traffic_node")
    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    actors_list = []
    rospy.Subscriber("obstacle_bound_update", Float32MultiArray, call_back_update)
    try:
        world = client.get_world()
        blueprint_library = world.get_blueprint_library()
        blueprint = "vehicle.audi.tt"
        actors_list = []
        with open(rospy.get_param("generate_traffic/objects_file"), "r") as file:
            objects = json.load(file)
            obstacles = objects["obstacles"]
            roads = objects["roads"]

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
            if obs["autopilot"]:
                actor.set_autopilot(True)
            actors_list.append(actor)

        obs_pub = rospy.Publisher("rda_obstacles", RdaObstacles, queue_size=10)
        real_pub = rospy.Publisher("real_obstacles", RdaObstacles, queue_size=10)

        rate = rospy.Rate(10)
        coordinates = []
        while not rospy.is_shutdown():
            world.wait_for_tick()

            if last_msg is not None:
                rospy.loginfo("Processing received coordinates:")
                cur_coordinates = [
                    (last_msg.data[i], last_msg.data[i + 1])
                    for i in range(0, len(last_msg.data), 2)
                ]
                for coord in cur_coordinates:
                    rospy.loginfo(f"Point: x={coord[0]}, y={coord[1]}")
                coordinates.extend(cur_coordinates)
                last_msg = None

            rda_obstacles = RdaObstacles()
            rda_obstacles.header = Header(stamp=rospy.Time.now(), frame_id="map")
            rda_obstacles.obstacles = []
            real_obstacles = RdaObstacles()
            real_obstacles.header = Header(stamp=rospy.Time.now(), frame_id="map")
            real_obstacles.obstacles = []

            for actor in actors_list:
                if not actor.is_alive:
                    continue

                transform = actor.get_transform()
                location = transform.location
                rotation = transform.rotation
                vertices = actor.bounding_box.get_local_vertices()
                vertices = [transform.transform(vertices[index]) for index in [0, 2, 6, 4]]
                original_polygon = ShapelyPolygon([(v.x, -v.y) for v in vertices])

                if "static" in str(actor.type_id):
                    coords = [(v.x, -v.y) for v in vertices]
                    center_x = sum([x for x, y in coords]) / 4
                    center_y = sum([y for x, y in coords]) / 4
                    translated_coords = [(x - center_x, y - center_y) for x, y in coords]
                    rotated_coords = [
                        rotate_point(x, y, rotation.yaw) for x, y in translated_coords
                    ]
                    final_coords = [(x + center_x, y + center_y) for x, y in rotated_coords]
                    original_polygon = ShapelyPolygon(final_coords)

                distance = 0.5 if str(actor.type_id).startswith("static") else 0.0
                scale_factor = 3
                if "static" not in str(actor.type_id):
                    scale_factor = 1.1
                if "cone" in str(actor.type_id):
                    scale_factor = 3.5
                if "can" in str(actor.type_id):
                    scale_factor = 4.0
                if check_exist(coordinates, [location.x, location.y]):
                    print(str(actor.type_id))
                    scale_factor = 1.1
                scaled_polygon = scale(
                    original_polygon, xfact=scale_factor, yfact=scale_factor, origin="centroid"
                )
                obstacle = RdaObstacle()
                obstacle.vertex = RosPolygon(
                    points=[
                        Point32(x=point[0], y=point[1])
                        for point in original_polygon.exterior.coords[:-1]
                    ]
                )
                obstacle.velocity = actor.get_velocity().length()
                obstacle.cone_type = "Static" if "static" in str(actor.type_id) else "Vehicle"
                rda_obstacles.obstacles.append(obstacle)

                obstacle = RdaObstacle()
                obstacle.vertex = RosPolygon(
                    points=[
                        Point32(x=point[0], y=point[1])
                        for point in scaled_polygon.exterior.coords[:-1]
                    ]
                )
                obstacle.velocity = actor.get_velocity().length()
                obstacle.cone_type = "Rpositive"
                real_obstacles.obstacles.append(obstacle)
            for road in roads:
                obstacle = RdaObstacle()
                obstacle.vertex = RosPolygon(points=[Point32(x=v["x"], y=-v["y"]) for v in road])
                obstacle.cone_type = "Vehicle"
                rda_obstacles.obstacles.append(obstacle)
                obstacle = RdaObstacle()
                obstacle.vertex = RosPolygon(points=[Point32(x=v["x"], y=-v["y"]) for v in road])
                obstacle.cone_type = "Rpositive"
                real_obstacles.obstacles.append(obstacle)
            obs_pub.publish(rda_obstacles)

            real_pub.publish(real_obstacles)
            rate.sleep()

    finally:
        rospy.loginfo("destroying {} actors".format(len(actors_list)))
        for actor in actors_list:
            if not actor.is_alive:
                continue
            actor.destroy()
