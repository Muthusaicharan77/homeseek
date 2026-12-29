cmake_minimum_required(VERSION 3.8)
project(homeseek_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ObjectDetection.msg"
  "msg/ObjectDetectionArray.msg"
  "msg/MemoryInstance.msg"
  "msg/MemoryInstanceArray.msg"
  "srv/RankInstances.srv"
  "srv/GetInstance.srv"
  "srv/ReportInstance.srv"
  "srv/GetCorrections.srv"
  "srv/ResetEpisode.srv"
  "srv/StartSearch.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
