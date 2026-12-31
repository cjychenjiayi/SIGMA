cmake_minimum_required(VERSION 3.0.2)
project(rda_ros)
find_package(catkin REQUIRED COMPONENTS geometry_msgs std_msgs message_generation)
# Generate the single-obstacle type and the stamped list consumed by RDA.
add_message_files(FILES RdaObstacle.msg RdaObstacles.msg)
generate_messages(DEPENDENCIES geometry_msgs std_msgs)
catkin_package(CATKIN_DEPENDS geometry_msgs std_msgs message_runtime)
