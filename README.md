# Perception

## RealSense block corners

The Harris node finds one visible corner per yellow, blue and green block.
It filters large coloured regions such as the blue platform, then chooses a
positive Harris peak near a vertex of each selected block's colour contour.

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

In another ROS 2 terminal, run `ros2 run rqt_image_view rqt_image_view` and select
`/harris_corner_node/image_annotated` to see the corners on the image.

Each available colour publishes on its own topic under `/harris_corner_node/`:
`yellow_corner`, `blue_corner` and `green_corner`. The `PointStamped` message
uses the image timestamp. Its x and y values are original image pixels measured
from the top left, and z is zero. The node sends no point for a missing colour
in that frame. The selected corner can vary with viewing angle and lighting.

The default camera topic is `/camera/camera/color/image_raw`. Use the ROS
parameters `image_topic`, `min_block_area` (pixels squared) or
`max_box_fraction` (fraction of the image) to adjust for another setup.
