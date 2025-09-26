add_executable (PointFeatures_3 "main.cpp" )

if (CMAKE_VERSION VERSION_GREATER 3.12)
  set_property(TARGET PointFeatures_3 PROPERTY CXX_STANDARD 20)
endif()

find_package(OpenCV REQUIRED)

include_directories(${OpenCV_INCLUDE_DIRS})

target_link_libraries(PointFeatures_3 ${OpenCV_LIBS})
