# Perception

To run the code : 
1. sudo apt install ros-jazzy-realsense2-camera
To run the code with all it's parameters : 
1. ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true align_depth.enable:=true

To run the code with laptop camera change the source to the laptop camera:
Currently the code runs on the intel realsense camera source.

To change from intel realsense camera source to laptop camera: 

First install laptop camera pkg on in your terminal : 
sudo apt update
sudo apt install ros-jazzy-usb-cam
sudo apt install ros-jazzy-camera-calibration

change the parameters from :

        self.declare_parameter('color_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('info_topic', '/camera/camera/color/camera_info')
        
To this : 
        self.declare_parameter('color_topic', '/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('info_topic', '/camera_info')
Then on one terminal run : 
ros2 run usb_cam usb_cam_node_exe --ros-args -p video_device:=/dev/video0 -p pixel_format:=yuyv2rgb

The other terminal run the edited perception_node 
