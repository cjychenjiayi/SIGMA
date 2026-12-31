#!/bin/bash
set -e
source /opt/rda/install/setup.bash
cd /demo/scenarios/Town04
export PYTHONPATH=/demo/ros:/demo/scenarios/Town06:$PYTHONPATH
timeout 45 bash -c 'until rostopic list 2>/dev/null | grep -qx /carla/agent_0/odometry; do sleep .3; done'
timeout 45 rostopic echo -n 1 /carla/agent_0/odometry/pose/pose/position
rosparam load config.yaml
# The parked row uses stronger speed tracking than the intersection.
if [[ $LAYOUT == 1 ]]; then rosparam set /wu 1.4; fi
python3 -u /demo/ros/camera.py >/runtime/logs/camera 2>&1 &
python3 -u /twist.py _role_name:=agent_0 __name:=carla_twist_to_control >/runtime/logs/twist 2>&1 &
timeout 165 python3 -u controller.py odom:=/carla/agent_0/odometry cmd_vel:=/carla/agent_0/twist
