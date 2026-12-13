# Perception

## Harris block corners

The Harris node searches for the visible silhouette vertices and face junctions
of each yellow, blue and green block. It filters out large coloured regions
such as the blue platform. Aim for at least three resolved vertices per block.
Each cuboid can produce up to seven points. Occlusion, low contrast and distance
can reduce the count, and the detector publishes the points it actually finds.

With your ROS 2 environment sourced, build the node from the repository root.

```bash
cd realsense_test
colcon --log-base log/harris build --base-paths src --build-base build/harris \
  --install-base install/harris --packages-select realsense_pkg
source install/harris/setup.bash
```

Choose an input when starting the node. For RealSense, start the camera driver
and run the node with its default settings.

```bash
ros2 run realsense_pkg harris_corner_node
```

For a built-in Linux webcam, run the detector directly.

```bash
ros2 run realsense_pkg harris_corner_node --ros-args -p input_source:=webcam
```

The webcam mode requests 640×480 at 30 FPS from `/dev/video0`. The accepted
settings depend on the camera and driver. If the selected device cannot produce
video, run `ls -l /dev/v4l/by-id/` or `ls /dev/video*`, then restart with the
appropriate option, for example `-p webcam_index:=2` after the input option.
Set `-p webcam_fps:=15` to request a lower rate. Stop the node with Ctrl+C before
switching the input source.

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

### Target selection and stable corners

The detector searches the full image. The optional `workspace_roi` gives
candidates in the working area extra weight. Values are
`[left, top, right, bottom]` as fractions of the original image dimensions.
For example, if the workbench is in the lower half of the image:

```bash
ros2 run realsense_pkg harris_corner_node --ros-args \
  -p input_source:=webcam -p 'workspace_roi:=[0.05, 0.45, 0.95, 0.98]'
```

The detector confirms corners over two frames, tolerates two missed corner
observations on a visible block, and keeps a short-lived position prior when
someone moves the block or depth is intermittent. It searches off the
platform. The default image area limit for an untracked candidate is
`max_box_fraction=0.06`. RealSense can accept larger close-up blocks when
their size agrees with a measured `block_side_m`. An oversized candidate
at a much greater distance, such as a blue display, is rejected using the
same measurement.

The preview shows `img` angles by default. These follow the image horizontal
axis and change with camera perspective. Use `show_image_angle:=false` to
show only calibrated yaw.

### RealSense depth and grasp pose

To favour closer blocks among the valid colour and shape candidates,
start the camera with synchronised colour and aligned depth.
For grasp output, install `ros-jazzy-tf2-ros-py` if it is missing.

```bash
ros2 launch realsense2_camera rs_launch.py camera_namespace:=camera \
  camera_name:=camera enable_color:=true enable_depth:=true \
  enable_sync:=true align_depth.enable:=true
```

In a separate terminal with ROS and the workspace sourced, run:

```bash
ros2 run realsense_pkg harris_corner_node --ros-args -p use_aligned_depth:=true
```

For a fixed RealSense on the robot, start automatic platform detection in
a sourced terminal. Place the rectangular raised work surface in the middle
and lower part of the frame. Keep the robot and camera still during the
scan and make the front edge visible.

```bash
ros2 run realsense_pkg harris_corner_node --ros-args -p auto_platform:=true
```

The node fits the surface from sparse aligned depth, looks for two
perpendicular physical boundaries, and confirms the frame in three
observations. The overlay shows the boundary and +X/+Y. The front-left
corner relative to the mounted view is the origin. +X follows the front
edge toward camera right, +Y runs into the platform, and +Z is the
outward surface normal. Yaw is the top edge direction measured
counterclockwise from +X, equivalent modulo 90 degrees for a square.
Position describes the top-face centre. No reference sheet is needed. When the front-left corner is out of view,
the node can lock onto the front edge and orient +X along it. The overlay
then reads `Front edge locked` and shows `local XY`. This frame uses the
measured front segment's midpoint as its origin and is published with a
`_front` suffix. Both frames measure yaw from the visible front direction.
The front-only fit uses a depth step or the visible transition from the
pale top to the blue front panel, checked against the measured plane. A
flat blue stripe or a background patch at conflicting depth is rejected.
At a low viewing angle, `Front face locked` means the node measured the
upright front panel in depth and the raised rim where it ends, then used
those to recover the top plane and +X. The pale-to-blue transition supplies
candidate pixels. The measured front plane and a depth increase above
the rim supply the geometric check. If depth around the white-to-blue
seam is missing, the node can use samples farther down the same panel
and verify its edge by comparing depth on both sides of a vertical side.
A blue area on a single flat background does not pass this test. This
path can produce a frame with no measured depth on the white top.
The status `Platform: weak blue-face depth` indicates insufficient
depth on the panel itself. `Platform: need depth at rim or side` indicates
that its boundary could not be verified in depth.

`Platform: show front edge` means the node needs a supported boundary
to resolve a direction in the detected plane. If another flat surface
dominates, set, for example,
`-p 'platform_search_roi:=[0.12, 0.35, 0.86, 0.90]'` to bias the initial
depth-plane search. Colour and corner detection still search the full frame.
Use the cyan outline to check that the detected reference is the intended
work surface. Re-run the detector after repositioning the camera or platform.

Automatic mode estimates the horizontal top face from colour and depth.
If top depth is sparse, it can also use a well-supported vertical face
to infer the yaw and centre of a cube on the platform. The overlay marks
these estimates with `side`. The common `block_height_m` and `block_side_m` parameters can constrain
the fit when the dimensions are known. The overlay distinguishes missing
or unsynchronised depth, incomplete platform edges and insufficient
block geometry. A lifted or tilted block can still be tracked in 2D.
Physical pose is published when depth supports either fit on the platform
with at least three confirmed corners. Automatic tracking uses a short
consensus window for the first position and yaw, then applies a median
and a small deadband to reduce jitter. It unwraps equivalent square axes
to keep the angle continuous and confirms large changes before publishing.
The overlay can briefly display the last estimate with `checking` while
waiting for confirmation. Such frames do not publish a new grasp pose.

`/harris_corner_node/{yellow,blue,green}_grasp_pose` publishes
`geometry_msgs/msg/PoseStamped` in `harris_platform_auto` or `harris_platform_auto_front` by default.
The automatic frame is attached to the camera's optical frame in TF.
Clients can use the team's calibrated transform from the camera to the
robot base and use the configured tool orientation and approach distance.
An existing independently calibrated work frame can still be passed as
`grasp_frame` instead of enabling automatic platform detection. In that
mode supply `platform_z_m`, `block_height_m`, and `block_side_m`.

Read a current pose with:

```bash
ros2 topic echo /harris_corner_node/blue_grasp_pose --once
```

### Block orientation for other ROS 2 nodes

With `auto_platform:=true` or a calibrated `grasp_frame`, subscribe to
`/harris_corner_node/{yellow,blue,green}_orientation` for the orientation
of the corresponding block as `geometry_msgs/msg/QuaternionStamped`.
The same detection publishes the orientation and the grasp pose, with
identical camera timestamps and frame IDs. The quaternion describes rotation
about the platform's +Z axis. It represents the calibrated block yaw,
which is equivalent modulo 90 degrees for a square. Use the frame ID in
the message when transforming the orientation to another frame.

The node publishes a new message only when it accepts a grasp pose for
that colour. Webcam and image-only modes provide pixel corners and the
image preview.

```bash
ros2 topic info /harris_corner_node/blue_orientation
ros2 topic echo /harris_corner_node/blue_orientation --once
```

### Preview and frame rate

Automatic mode tracks corners across frames. New corners need repeated
support and confirmed corners survive brief misses while the block remains
visible. Small box and corner shifts are smoothed, and larger movements
catch up more quickly. The preview continues at the camera input rate
when processing can keep pace.

The platform fit uses a subsampled depth grid and runs during startup or
reacquisition. After lock, the node validates a sparse set of reference
pixels against the existing plane. Block top fitting uses local depth
patches. If the RealSense wrapper supports the paired RGBD stream, add
`enable_rgbd:=true` to its launch command and start the detector with
`-p rgbd_topic:=/camera/camera/rgbd` to use the camera-paired messages.
This uses a one-message queue and avoids waiting to match separate ROS
topics.

The preview is generated when subscribed and is 480 pixels wide at most
by default. Use `preview_width:=640` for a larger preview or
`preview_width:=0` for the original size. The detector searches at up to
320 pixels across and evaluates corners in the selected block regions.
Use `search_width:=480` if small or distant blocks need finer colour search.
Webcam mode requests MJPEG by default. If frames do not arrive with that
format, restart with `-p webcam_mjpeg:=false`.

Compare reception rates with the relevant nodes running. For webcam mode,
run the second command to measure the annotated output.

```bash
timeout 10s ros2 topic hz /camera/camera/color/image_raw
timeout 10s ros2 topic hz /harris_corner_node/image_annotated
```
