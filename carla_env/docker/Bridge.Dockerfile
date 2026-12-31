# Build the headless ROS 1 bridge from the pinned upstream checkout.
FROM ros:noetic-ros-base
SHELL ["/bin/bash", "-ec"]
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3-pip python3-opencv ros-noetic-derived-object-msgs ros-noetic-cv-bridge \
    ros-noetic-tf ros-noetic-visualization-msgs ros-noetic-shape-msgs \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m pip install --no-cache-dir --upgrade pip==24.3.1
RUN python3 -m pip install --no-cache-dir carla==0.9.13 transforms3d==0.3.1
WORKDIR /opt/carla-ros-bridge
COPY carla_msgs src/carla_msgs
COPY carla_common src/carla_common
COPY carla_ros_bridge src/carla_ros_bridge
COPY ros_compatibility src/ros_compatibility
COPY carla_spawn_objects src/carla_spawn_objects
RUN source /opt/ros/noetic/setup.bash && catkin_make -j2 -DCATKIN_ENABLE_TESTING=OFF install
RUN sed -i '/^exec /i source /opt/carla-ros-bridge/install/setup.bash' /ros_entrypoint.sh
# Upstream node scripts use /usr/bin/env python on ROS 1.
RUN ln -s /usr/bin/python3 /usr/local/bin/python && \
    cp install/lib/carla_ros_bridge/CARLA_VERSION install/lib/python3/dist-packages/carla_ros_bridge/
