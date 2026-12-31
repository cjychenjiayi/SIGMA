FROM carla-ros-bridge:noetic
SHELL ["/bin/bash","-ec"]
RUN python3 -m pip install --no-cache-dir numpy==1.23.5 scipy==1.10.1 cvxpy==1.4.2 ecos==2.0.14 osqp==0.6.7.post3 shapely==1.8.5.post1 pathos==0.3.2 Pillow==10.4.0
WORKDIR /opt/rda
# Compile ROS message types into the image. The launcher mounts controller code at runtime.
COPY rda_ros src/rda_ros
RUN source /opt/carla-ros-bridge/install/setup.bash && catkin_make -j2 install
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN source install/setup.bash && python3 -c 'from rda_ros.msg import RdaObstacles; import carla, rospy, cvxpy, tf; assert "ECOS" in cvxpy.installed_solvers()'
