# Perception

## RealSense block corners

The Harris node searches for the visible silhouette vertices and face junctions
of each yellow, blue and green block. It filters out large coloured regions
such as the blue platform. Aim for at least three resolved vertices per block.
Each cuboid can produce up to seven points. Occlusion, low contrast and distance
can reduce the count, and the detector publishes the points it actually finds.

With your ROS 2 environment sourced, run these commands from the repository root
while the RealSense camera is publishing its colour image. This puts the
build in a fresh subdirectory so it can run from a downloaded snapshot too.

```bash
cd realsense_test
colcon --log-base log/harris build --base-paths src --build-base build/harris \
  --install-base install/harris --packages-select realsense_pkg
source install/harris/setup.bash
ros2 run realsense_pkg harris_corner_node
```

In another ROS 2 terminal, open the annotated image with:

```bash
ros2 run rqt_image_view rqt_image_view /harris_corner_node/image_annotated
```

Under `/harris_corner_node/`, the `yellow_corners`, `blue_corners` and
`green_corners` topics each publish a `PointCloud2` for each input timestamp.
The x and y fields contain original image-pixel coordinates from the top left.
The z field is zero. An empty cloud means that no corner of that colour was
found in that frame. The singular `yellow_corner`, `blue_corner` and
`green_corner` topics still publish one representative `PointStamped` for
existing subscribers.

The node keeps only the newest pending camera frame. It searches for colours on
a 320-pixel-wide image by default, then checks the individual candidate regions.
The preview is generated while subscribed and is at most 640 pixels wide by
default. Set `preview_width:=0` for the original size or `search_width:=480` to
make small blocks easier to find when starting with `--ros-args -p`.

The default camera topic is `/camera/camera/color/image_raw`. Use the ROS
parameters `image_topic`, `min_block_area` (pixels squared) or
`max_box_fraction` (fraction of the image) to adjust for another setup.

With the camera and Harris node running, compare the input and output reception
rates. The rate check temporarily subscribes to the preview and activates it.

```bash
timeout 10s ros2 topic hz /camera/camera/color/image_raw
timeout 10s ros2 topic hz /harris_corner_node/image_annotated
```
