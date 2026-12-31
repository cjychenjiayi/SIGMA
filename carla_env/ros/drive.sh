#!/bin/bash
set -e
source /opt/rda/install/setup.bash
export PYTHONPATH=/demo/ros:$PYTHONPATH
cd "/demo/scenarios/$SCENARIO_TOWN"
# Wait for a live ego pose before placing traffic and starting RDA.
timeout 35 bash -c 'until rostopic list 2>/dev/null | grep -qx /carla/agent_0/odometry; do sleep .3; done'
timeout 45 rostopic echo -n 1 /carla/agent_0/odometry/pose/pose/position
rosparam load config.yaml
rosparam set /generate_traffic/objects_file "$PWD/objects.json"
python3 -u /demo/ros/camera.py >/runtime/logs/camera 2>&1 &
python3 -u /twist.py _role_name:=agent_0 __name:=carla_twist_to_control >/runtime/logs/twist 2>&1 &
python3 -u traffic.py __name:=generate_traffic >/runtime/logs/traffic 2>&1 &
# Wait for the first obstacle message before starting the controller.
timeout 25 rostopic echo -n 1 /rda_obstacles/header
sleep 1
exec python3 -u -c 'from core import rda_core; rda_core().control()' odom:=/carla/agent_0/odometry cmd_vel:=/carla/agent_0/twist
