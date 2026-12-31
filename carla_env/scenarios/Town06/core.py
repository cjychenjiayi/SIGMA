# Adapted from hanruihua/rda_ros for CARLA route and obstacle updates, 2026-12-31.
"""Run the highway RDA controller with reference changes at control ticks."""

from bridge import tick
import numpy as np
import rospy
from geometry_msgs.msg import Twist, PoseStamped, Point
from nav_msgs.msg import Odometry, Path
from RDA_planner.mpc import MPC
from rda_ros.msg import RdaObstacles
from collections import namedtuple
from math import atan2
import cv2
from visualization_msgs.msg import Marker, MarkerArray
import tf
import os
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import copy
from std_msgs.msg import Int32
from std_msgs.msg import Float32MultiArray
import time
from std_msgs.msg import String
import json
from rosgraph_msgs.msg import Clock

car_tuple = namedtuple("car_tuple", "G h cone_type wheelbase max_speed max_acce")
rda_obs_tuple = namedtuple(
    "rda_obs_tuple", "center radius vertex cone_type velocity"
)  # vertex: 2*number of vertex


def cal_dist(point1, point2):
    x1, y1, z1 = point1
    x2, y2, z2 = point2
    return ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5


def insert(point_list, middle=1):
    lst = None
    ret = []
    for poi in point_list:
        ret.append(poi)
        if lst == None:
            lst = poi
            continue
        x, y, z = lst
        x_cur, y_cur, z_cur = poi
        print("insert!!!!")
        print(lst, poi)
        for i in range(middle):
            x_insert = (x_cur - x) * (i + 1) / (middle + 1) + x
            y_insert = (y_cur - y) * (i + 1) / (middle + 1) + y
            z_insert = (z_cur - z) * (i + 1) / (middle + 1) + z
            ret.append([x_insert, y_insert, z_insert])
        ret.append(lst)
        lst = poi
    ret.append(lst)
    return ret


def load_txt_file(file_path):
    waypoint_list = []
    lst = None
    with open(file_path, "r") as file:
        for line in file:
            x, y, z = map(float, line.strip().split(","))
            if lst == None:
                waypoint_list.append([x, -y, z])
                lst = [x, -y, z]
            else:
                if cal_dist(lst, [x, -y, z]) > 0:
                    waypoint_list.append([x, -y, z])
                    lst = [x, -y, z]
    return waypoint_list


def load_txt_files(folder_path):
    all_waypoint_lists = []
    sorted_filenames = sorted(
        [filename for filename in os.listdir(folder_path) if filename.endswith(".txt")]
    )
    for filename in sorted_filenames:
        file_path = os.path.join(folder_path, filename)
        waypoint_list = load_txt_file(file_path)
        all_waypoint_lists.append(waypoint_list)
    return all_waypoint_lists


class rda_core:
    def __init__(self) -> None:

        self.vel_pub = rospy.Publisher("cmd_vel", Twist, queue_size=10)
        self.path_pub = rospy.Publisher("rda_path", Path, queue_size=10)
        self.local_pub = rospy.Publisher("local_path", Path, queue_size=10)
        self.cloud_pub = rospy.Publisher("cloud_path", Path, queue_size=10)
        self.ref_path_pub = rospy.Publisher("rda_ref_path", Path, queue_size=10)
        self.ref_traj_pub = rospy.Publisher("rda_ref_traj", Path, queue_size=10)
        self.obs_pub = rospy.Publisher("rda_obs_marker", MarkerArray, queue_size=10)
        self.lane_pub = rospy.Publisher("marker_array", MarkerArray, queue_size=10)
        self.cur_control = rospy.Publisher("controller", Int32, queue_size=10)
        self.obstacle_bound_update = rospy.Publisher(
            "obstacle_bound_update", Float32MultiArray, queue_size=10
        )
        self.vehicle_state_pub = rospy.Publisher("vehicle_state", Float32MultiArray, queue_size=10)
        self.forward_sim_pub = rospy.Publisher("forward_sim", String, queue_size=10)
        rospy.init_node("rda_node", anonymous=False)
        image_topic = "/carla/agent_0/rgb_front/image"
        self.bridge = CvBridge()
        self.cnt = 0
        self.listener = tf.TransformListener()
        car_info = rospy.get_param(
            "car_info",
            {
                "length": 4.6,
                "width": 1.6,
                "wheelbase": 3,
                "cone_type": "Rpositive",
                "max_speed": [5, 1],
                "max_acce": [8, 0.5],
            },
        )  # 'length, width, wheelbase, cone_type, max_speed, max_acce'
        receding = rospy.get_param("receding", 15)
        iter_num = rospy.get_param("iter_num", 3)
        enable_reverse = rospy.get_param("enable_reverse", False)
        rda_obstacle = rospy.get_param("rda_obstacle", False)
        sample_time = rospy.get_param("sample_time", 0.1)
        process_num = rospy.get_param("process_num", 4)
        iter_threshold = rospy.get_param("iter_threshold", 0.2)
        slack_gain = rospy.get_param("slack_gain", 8)
        max_sd = rospy.get_param("max_sd", 1.0)
        min_sd = rospy.get_param("min_sd", 0.1)
        ws = rospy.get_param("ws", 1.2)
        wu = rospy.get_param("wu", 0.5)
        ro1 = rospy.get_param("ro1", 200)
        ro2 = rospy.get_param("ro2", 1.0)
        obstacle_order = rospy.get_param("obstacle_order", True)
        self.max_obstacle_num = rospy.get_param("max_obstacle_num", 4)

        self.min_turn_radius = rospy.get_param("min_turn_radius", 1.0)
        self.goal_threshold = rospy.get_param("goal_threshold", 0.2)
        self.static_ref_path = rospy.get_param("static_ref_path", False)
        self.eps = rospy.get_param("eps", 0.3)  # for dbscan
        self.min_samples = rospy.get_param("min_samples", 3)  # for dbscan
        self.static_obstacle = rospy.get_param("static_obstacle", False)  # for scan to box
        self.calibrate = False  # for static_obstacle
        # The ROS bridge maps positive linear.x to throttle (linear.x / 10).
        # This RDA target does not prescribe the measured CARLA speed.
        self.ref_speed = rospy.get_param("ref_speed", 4.2)
        self.obs_detect_threshold = rospy.get_param("obs_detect_threshold", 10)  # ref speeds

        self.ref_path_list = None
        self.obs_list = []
        self.robot_state = None
        self.odom_robot_state = None
        car_info_tuple = self.generate_car_tuple(car_info)
        obstacle_template_list = [
            {"edge_num": 3, "obstacle_num": 0, "cone_type": "norm2"},
            {"edge_num": 4, "obstacle_num": self.max_obstacle_num, "cone_type": "Rpositive"},
        ]  # define the number of obstacles in advance
        self.rda_opt = MPC(
            car_info_tuple,
            [],
            receding,
            sample_time,
            iter_num,
            enable_reverse,
            rda_obstacle,
            process_num=process_num,
            iter_threshold=iter_threshold,
            slack_gain=slack_gain,
            max_sd=max_sd,
            min_sd=min_sd,
            ws=ws,
            wu=wu,
            ro1=ro1,
            ro2=ro2,
            obstacle_order=obstacle_order,
            obstacle_template_list=obstacle_template_list,
        )
        txt_path = "/demo/scenarios/Town06/ref_path.txt"
        point_array = load_txt_file(txt_path)
        waypoint_file = "/demo/scenarios/Town06/waypoints"
        self.waypoint_lists = load_txt_files(waypoint_file)
        self.have_changed_lane = False
        self.lane_change_2 = False
        self.max_lane = 5
        self.ref_path_list = [np.c_[point] for point in self.waypoint_lists[2]]
        self.rda_opt.update_ref_path(self.ref_path_list)
        self.arrive_flag = False
        self.actual_speed = 0.0
        self.actual_yaw_rate = 0.0
        self.obs_list_2 = []
        self.loc = []
        self.key = []
        self.have_changed_lane_message = True
        self.have_changed_lane_2 = False
        rospy.Subscriber("rda_obstacles", RdaObstacles, self.obstacle_callback_2)
        rospy.Subscriber("real_obstacles", RdaObstacles, self.obstacle_callback)
        rospy.Subscriber("odom", Odometry, self.odom_callback)
        rospy.Subscriber("ref_path", Path, self.path_callback)
        rospy.Subscriber("move_base_simple/goal", PoseStamped, self.goal_callback)
        self.show = 0
        self.start_time = None
        self.time = 0
        self.carla_time_subscriber = rospy.Subscriber("/clock", Clock, self.clock_callback)
        self.mode_list = ["base", "pcs_v1", "pcs_v2", "sahp"]
        self.mode = "sahp"
        with open("/demo/scenarios/Town06/mode.txt", "r") as f:
            text = f.read()
            for md in self.mode_list:
                if md in text:
                    self.mode = md
                    break
            pass
        self.output_path = f"/runtime/tmp/output_{self.mode}.txt"

    def clock_callback(self, msg):
        current_time = msg.clock.to_sec()

        if self.start_time is None:
            self.start_time = current_time
            self.time = 0
        else:
            self.time = current_time - self.start_time

    def control(self):
        """Run the local control loop at 10 Hz without waiting for inference."""
        rate = rospy.Rate(20)
        while not rospy.is_shutdown():
            try:
                (trans, rot) = self.listener.lookupTransform("/map", "/map", rospy.Time(0))
            except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
                rospy.loginfo_throttle(1, "waiting for tf for the tranform from odom to map")
                continue
            self.robot_state = rda_core.odom_to_map(self.odom_robot_state, trans, rot)

            if self.robot_state is None:
                rospy.loginfo_throttle(1, "waiting for robot states")
                continue

            cur_loc = self.robot_state.flatten().tolist()
            cur_state = tick(self)
            cur_key_show = cur_state
            self.cur_control.publish(cur_state)

            rda_obs_markers = self.convert_to_markers(self.obs_list)
            self.obs_pub.publish(rda_obs_markers)

            if not self.ref_path_list:
                rospy.loginfo_throttle(1, "waiting for reference path")
                continue
            else:
                ref_path = self.convert_to_path(self.ref_path_list, "map")
                self.ref_path_pub.publish(ref_path)

            opt_vel, info = self.rda_opt.control(self.robot_state, self.ref_speed, self.obs_list)

            if self.arrive_flag:
                opt_vel = np.zeros((2, 1))
                print("arrive at the goal!")

            actual_speed = self.actual_speed
            if actual_speed > 6.5:
                opt_vel[1, 0] *= 0.8
            output_robo = rda_core.np_to_list(self.robot_state)
            output_vel = rda_core.np_to_list(opt_vel)

            actual_yaw_rate = self.actual_yaw_rate
            if abs(output_vel[1]) < 0.005:
                output_vel[1] = 0
            print(f"Vehicle State: x: {output_robo[0]}  y:{output_robo[1]}")
            print(f"Prediction: Throttle: {output_vel[0]}  Steer: {output_vel[1]}")
            print(f"Speed: {actual_speed}  Yaw: {actual_yaw_rate}")
            print(f"Time: {self.time}")
            state_msg = Float32MultiArray()
            message_data = [
                output_robo[0],
                output_robo[1],
                output_robo[2],
                output_vel[0],
                output_vel[1],
                self.time,
                cur_state,
                actual_speed,
                actual_yaw_rate,
            ]
            with open(self.output_path, "a") as f:
                f.write(str(message_data) + "\n")
            state_msg.data = message_data
            self.vehicle_state_pub.publish(state_msg)
            self.online_steer = float(output_vel[1])
            vel = self.convert_to_twist(opt_vel)
            rda_path = self.convert_to_path(info["opt_state_list"], "map")
            rda_traj = self.convert_to_path(info["ref_traj_list"], "map")
            self.ref_traj_pub.publish(rda_traj)
            self.vel_pub.publish(vel)
            self.path_pub.publish(rda_path)
            cur_poi = [output_robo[0], output_robo[1], 0]
            self.loc.append(cur_poi)
            self.key.append(cur_key_show)
            lane_maker = self.generate_marker_array(self.loc, self.key)
            self.lane_pub.publish(lane_maker)
            rate.sleep()

    def convert_to_markers(self, obs_list):

        marker_array = MarkerArray()

        for obs_index, obs in enumerate(obs_list):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.type = marker.LINE_LIST
            marker.header.stamp = rospy.get_rostime()

            marker.scale.x = 0.5

            marker.color.a, marker.color.r, marker.color.g, marker.color.b = 0.4, 0.0, 0.0, 0.6

            temp_matrix = np.hstack((obs.vertex, obs.vertex[:, 0:1]))
            for i in range(temp_matrix.shape[1] - 1):
                vp = temp_matrix[:, i]
                vp1 = temp_matrix[:, i + 1]
                marker.points.append(Point(vp[0], vp[1], 0))
                marker.points.append(Point(vp1[0], vp1[1], 0))

            marker.id = obs_index
            marker_array.markers.append(marker)

        return marker_array

    def generate_marker_array(self, loc, key):
        marker_array = MarkerArray()
        for i, point in enumerate(loc):
            marker = Marker()
            marker.header.frame_id = "map"
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.scale.x = marker.scale.y = marker.scale.z = 1
            marker.pose.orientation.w = 1.0
            marker.id = i

            marker.pose.position.x = point[0]
            marker.pose.position.y = point[1]
            marker.pose.position.z = point[2]

            if key[i] == 0:
                marker.color.r = 1
                marker.color.g = 0.7
                marker.color.b = 0.0
                marker.color.a = 0.6
            elif key[i] == 1:
                marker.color.r = 0.5
                marker.color.g = 0.76
                marker.color.b = 0.85
                marker.color.a = 1.0
            else:
                marker.color.r = 0.4
                marker.color.g = 0.89
                marker.color.b = 0.4
                marker.color.a = 1.0
            marker_array.markers.append(marker)
        return marker_array

    def odom_callback(self, data):
        """Update the vehicle pose and velocity used by the next control tick."""
        x = data.pose.pose.position.x
        y = data.pose.pose.position.y
        theta = rda_core.quat_to_yaw(data.pose.pose.orientation)
        actual_speed = data.twist.twist.linear.x
        actual_yaw_rate = data.twist.twist.angular.z
        self.actual_speed = actual_speed
        self.actual_yaw_rate = actual_yaw_rate
        self.odom_robot_state = np.array([[x], [y], [theta]])

    # Translate ROS obstacle messages into the geometry used by the local solver.
    def obstacle_callback(self, RdaObstacles):
        temp_obs_list = []
        obstacle_list = []
        if self.max_obstacle_num == 0:
            return

        for rda_obs in RdaObstacles.obstacles:
            if rda_obs.cone_type == "norm2":
                center = np.array([[rda_obs.center.x], [rda_obs.center.y]])
                radius = rda_obs.radius
                velocity = rda_obs.velocity

                circle_obs = rda_obs_tuple(
                    center, radius, None, rda_obs.cone_type, velocity
                )  # 'center radius vertex cone_type velocity'
                temp_obs_list.append(circle_obs)

            elif rda_obs.cone_type == "Rpositive":
                vertex_list = [np.array([[p.x], [p.y]]) for p in rda_obs.vertex.points]
                vertexes = np.hstack(vertex_list)
                velocity = rda_obs.velocity
                vertices = np.array([[v[0, 0], v[1, 0]] for v in vertex_list])
                obstacle_list.append(vertices)
                polygon_obs = rda_obs_tuple(None, None, vertexes, rda_obs.cone_type, velocity)
                temp_obs_list.append(polygon_obs)
            else:
                rospy.loginfo_throttle(1, "worng cone type")

        self.obs_list[:] = temp_obs_list[:]

    def obstacle_callback_2(self, RdaObstacles):
        tot_vertexes_list = []
        if self.max_obstacle_num == 0:
            return

        for rda_obs in RdaObstacles.obstacles:
            vertex_list = [np.array([[p.x], [p.y]]) for p in rda_obs.vertex.points]
            vertexes = np.hstack(vertex_list)
            tot_vertexes_list.append([vertexes, rda_obs.cone_type])

        self.obs_list_2[:] = tot_vertexes_list[:]

    def path_callback(self, path):
        if self.static_ref_path and len(self.ref_path_list) != 0:
            return

        else:
            self.ref_path_list = []
            for pose in path.poses:
                x = pose.pose.position.x
                y = pose.pose.position.y
                theta = rda_core.quat_to_yaw(pose.pose.orientation)
                state = np.array([[x], [y], [theta]])
                self.ref_path_list.append(state)
            self.rda_opt.update_ref_path(self.ref_path_list)

    def goal_callback(self, goal):

        x = goal.pose.position.x
        y = goal.pose.position.y
        theta = rda_core.quat_to_yaw(goal.pose.orientation)
        self.goal = np.array([[x], [y], [theta]])
        print("rda goal:", self.goal)
        print("rda start:", self.robot_state)
        if np.linalg.norm(self.robot_state - self.goal) < self.goal_threshold:
            rospy.loginfo_throttle(1, "move to goal")
            self.arrive_flag = True
        else:
            rospy.loginfo_throttle(1, "new goal")
            point_list = [self.robot_state, self.goal]
            self.ref_path_list = self.cg.generate_curve(
                "dubins", point_list, 0.05, self.min_turn_radius, True
            )
            self.rda_opt.update_ref_path(self.ref_path_list)
            self.arrive_flag = False

        self.calibrate = True

    def convert_to_twist(self, rda_vel):
        """Map the RDA control vector to the ROS twist converter input."""
        vel = Twist()
        vel.linear.x = rda_vel[0, 0]
        vel.angular.z = rda_vel[1, 0]
        return vel

    def convert_to_path(self, state_list, frame_id="map"):

        path = Path()
        path.header.seq = 0
        path.header.stamp = rospy.get_rostime()
        path.header.frame_id = frame_id

        for i in range(len(state_list)):
            ps = PoseStamped()
            ps.header.seq = i
            ps.header.stamp = rospy.get_rostime()
            ps.header.frame_id = frame_id

            ps.pose.position.x = state_list[i][0, 0]
            ps.pose.position.y = state_list[i][1, 0]
            ps.pose.orientation.w = 1
            path.poses.append(ps)

        return path

    def generate_car_tuple(self, car_info):

        if car_info is None:
            print("Lack of car information, please check the car_info in config file")
            return

        length = car_info["length"]
        width = car_info["width"]
        wheelbase = car_info["wheelbase"]

        start_x = -(length - wheelbase) / 2
        start_y = -width / 2

        point0 = np.array([[start_x], [start_y]])  # left bottom point
        point1 = np.array([[start_x + length], [start_y]])
        point2 = np.array([[start_x + length], [start_y + width]])
        point3 = np.array([[start_x], [start_y + width]])

        vertex = np.hstack((point0, point1, point2, point3))

        G, h = self.generate_Gh(vertex)

        cone_type = car_info["cone_type"]
        max_speed = car_info["max_speed"]
        max_acce = car_info["max_acce"]

        car_info_tuple = car_tuple(G, h, cone_type, wheelbase, max_speed, max_acce)

        return car_info_tuple

    # Convert the vehicle polygon to half-space constraints for RDA.
    def generate_Gh(self, vertex):

        num = vertex.shape[1]

        G = np.zeros((num, 2))
        h = np.zeros((num, 1))

        for i in range(num):
            if i + 1 < num:
                pre_point = vertex[:, i]
                next_point = vertex[:, i + 1]
            else:
                pre_point = vertex[:, i]
                next_point = vertex[:, 0]

            diff = next_point - pre_point

            a = diff[1]
            b = -diff[0]
            c = a * pre_point[0] + b * pre_point[1]

            G[i, 0] = a
            G[i, 1] = b
            h[i, 0] = c

        return G, h

    def find_road_and_triangle(self, real_point):
        min_distance = float("inf")
        road_id = -1
        triangle_points = None
        point = rda_core.np_to_list(real_point)[:-1]
        for idx, waypoints in enumerate(self.waypoint_lists):
            for i in range(len(waypoints) - 1):
                p1 = waypoints[i][:-1]
                p2 = waypoints[i + 1][:-1]
                if self.is_obtuse_triangle(point, p1, p2):
                    dist = self.point_to_segment_distance(p1, p2, point)
                    if dist < min_distance:
                        min_distance = dist
                        road_id = idx
                        triangle_points = [i, i + 1]
                    break

        return road_id, triangle_points

    # Splice the current route into the target lane. The start index and transition
    # length count waypoints, not metres or control cycles.
    def lane_change(self, cur_lane, var_id, middle_point=2, start_index=None):
        if var_id == 0:
            return copy.deepcopy(self.ref_path_list)
        if var_id + cur_lane >= self.max_lane or var_id + cur_lane < 0:
            return None
        if start_index == None:
            start_index = self.cur_index
        else:
            pass
        current_path = copy.deepcopy([rda_core.np_to_list(ref) for ref in self.ref_path_list])
        target_path = copy.deepcopy(self.waypoint_lists[cur_lane + var_id])
        start_wp = current_path[start_index]
        end_wp = target_path[start_index + middle_point]
        transition_wps = self.interpolate_waypoints(start_wp, end_wp, middle_point)
        return rda_core.to_format(
            current_path[:start_index] + transition_wps + target_path[start_index + middle_point :]
        )

    @staticmethod
    def quat_to_yaw(quater):

        x = quater.x
        y = quater.y
        z = quater.z
        w = quater.w
        raw = atan2(2 * (w * z + x * y), 1 - 2 * (pow(z, 2) + pow(y, 2)))
        return raw

    @staticmethod
    def quat_to_yaw_list(quater):

        x = quater[0]
        y = quater[1]
        z = quater[2]
        w = quater[3]
        raw = atan2(2 * (w * z + x * y), 1 - 2 * (pow(z, 2) + pow(y, 2)))
        return raw

    @staticmethod
    def odom_to_map(odom_state, trans, rot):
        raw = rda_core.quat_to_yaw_list(rot)
        rot_matrix = np.array([[np.cos(raw), -np.sin(raw)], [np.sin(raw), np.cos(raw)]])
        trans_matrix = np.array([[trans[0]], [trans[1]]])

        if odom_state is None:
            return None

        map_state = np.zeros((3, 1))

        map_state[0:2] = rot_matrix @ odom_state[0:2] + trans_matrix
        map_state[2, 0] = odom_state[2, 0] + raw

        return map_state

    @staticmethod
    def np_to_list(point: np.ndarray):
        return point.flatten().tolist()

    @staticmethod
    def to_format(cur_list):
        ret = []
        for index in cur_list:
            ret.append(np.array(copy.deepcopy(index)).reshape(3, 1))
        return ret

    @staticmethod
    def interpolate_waypoints(start_wp, end_wp, num_points, control_points=None):
        start_x, start_y, start_theta = start_wp
        end_x, end_y, end_theta = end_wp
        T = 1.0
        boundary_conditions = np.array([[0, 0, 0], [T, 0, 0]])
        A = np.array(
            [
                [0, 0, 0, 0, 0, 1],
                [T**5, T**4, T**3, T**2, T, 1],
                [0, 0, 0, 0, 1, 0],
                [5 * T**4, 4 * T**3, 3 * T**2, 2 * T, 1, 0],
                [0, 0, 0, 2, 0, 0],
                [20 * T**3, 12 * T**2, 6 * T, 2, 0, 0],
            ]
        )

        b_x = [start_x, end_x, 0, 0, 0, 0]
        b_y = [start_y, end_y + 0.5, 0, 0, 0, 0]

        coeffs_x = np.linalg.solve(A, b_x)
        coeffs_y = np.linalg.solve(A, b_y)

        waypoints = []
        for i in range(num_points + 1):
            t = i / num_points * T
            x = np.polyval(coeffs_x, t)
            y = np.polyval(coeffs_y, t)
            theta = np.arctan2(
                np.polyval(np.polyder(coeffs_y), t), np.polyval(np.polyder(coeffs_x), t)
            )
            waypoints.append((x, y, theta))

        return waypoints

    @staticmethod
    def is_obtuse_triangle(p, p1, p2):
        def vector_angle(v1, v2):
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            return cos_angle

        v1 = np.array(p) - np.array(p1)
        v2 = np.array(p2) - np.array(p1)
        cos_angle1 = vector_angle(v1, v2)

        v1 = np.array(p) - np.array(p2)
        v2 = np.array(p1) - np.array(p2)
        cos_angle2 = vector_angle(v1, v2)

        is_angle1_acute = cos_angle1 > 0
        is_angle2_acute = cos_angle2 > 0

        return is_angle1_acute and is_angle2_acute

    @staticmethod
    def point_to_segment_distance(p1, p2, p):
        p1, p2, p = np.array(p1), np.array(p2), np.array(p)
        line_vec = p2 - p1
        p_vec = p - p1
        line_len = np.linalg.norm(line_vec)
        line_unitvec = line_vec / line_len
        p_vec_scaled = p_vec / line_len
        t = np.dot(line_unitvec, p_vec_scaled)
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        nearest = line_vec * t
        dist = np.linalg.norm(nearest - p_vec)
        return abs(dist)
