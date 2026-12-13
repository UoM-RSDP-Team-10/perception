"""Publish Harris corners and an annotated colour image."""

from collections import deque
from functools import partial
from math import cos, degrees, isfinite, sin
from time import monotonic

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped, PoseStamped, QuaternionStamped, TransformStamped
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header

from .automatic_platform import PlatformTracker
from .corner_tracking import BlockTrack
from .grasp_geometry import DepthFrame, camera_intrinsics, rotation_matrix
from .harris_corners import COLOUR_RANGES, detect_blocks


class HarrisCornerNode(Node):
    """Publish image corners and, when calibrated, block poses and orientations."""

    def __init__(self):
        """Read detection parameters and connect the ROS topics."""
        super().__init__('harris_corner_node')
        self.declare_parameter('input_source', 'realsense')
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('webcam_index', 0)
        self.declare_parameter('webcam_fps', 30)
        self.declare_parameter('webcam_mjpeg', True)
        self.declare_parameter('min_block_area', 150.0)
        self.declare_parameter('max_box_fraction', 0.06)
        self.declare_parameter('search_width', 320)
        self.declare_parameter('preview_width', 480)
        self.declare_parameter('show_image_angle', True)
        self.declare_parameter('workspace_roi', [0.0, 0.0, 1.0, 1.0])
        self.declare_parameter('use_aligned_depth', False)
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('rgbd_topic', '')
        self.declare_parameter('auto_platform', False)
        self.declare_parameter('platform_search_roi', [0.08, 0.30, 0.92, 0.93])
        self.declare_parameter('auto_platform_frame', 'harris_platform_auto')
        self.declare_parameter('grasp_frame', '')
        self.declare_parameter('platform_z_m', 0.0)
        self.declare_parameter('block_height_m', 0.0)
        self.declare_parameter('block_side_m', 0.0)
        self.declare_parameter('top_tolerance_m', 0.006)

        self.min_block_area = self.get_parameter('min_block_area').value
        self.max_box_fraction = self.get_parameter('max_box_fraction').value
        self.search_width = self.get_parameter('search_width').value
        self.preview_width = self.get_parameter('preview_width').value
        self.show_image_angle = self.get_parameter('show_image_angle').value
        self.workspace_roi = tuple(self.get_parameter('workspace_roi').value)
        self.grasp_frame = self.get_parameter('grasp_frame').value
        self.auto_platform = self.get_parameter('auto_platform').value
        self.platform_search_roi = tuple(self.get_parameter('platform_search_roi').value)
        self.platform_tracker = None
        self.platform_camera_key = None
        self.platform_lock = None
        self.depth_status = 'Yaw waiting for aligned depth'
        if self.auto_platform:
            if self.grasp_frame:
                raise ValueError('Use either auto_platform or an existing grasp_frame.')
            self.grasp_frame = self.get_parameter('auto_platform_frame').value
        self.block_side = self.get_parameter('block_side_m').value
        block_height = self.get_parameter('block_height_m').value
        self.block_height = block_height
        self.top_z = self.get_parameter('platform_z_m').value + block_height
        self.top_tolerance = self.get_parameter('top_tolerance_m').value
        self.camera_info = None
        self.intrinsics_key = None
        self.intrinsics = None
        self.tracks = {}
        if self.min_block_area <= 0 or not 0 < self.max_box_fraction <= 1:
            raise ValueError(
                'min_block_area must be positive and '
                'max_box_fraction must be in (0, 1].'
            )
        if self.search_width < 32 or self.preview_width < 0:
            raise ValueError('search_width must be at least 32 and preview_width at least 0.')
        for name, roi in (('workspace_roi', self.workspace_roi),
                          ('platform_search_roi', self.platform_search_roi)):
            if len(roi) != 4 or not (0 <= roi[0] < roi[2] <= 1 and 0 <= roi[1] < roi[3] <= 1):
                raise ValueError(f'{name} must be [left, top, right, bottom] fractions.')

        input_source = self.get_parameter('input_source').value
        self.rgbd_topic = self.get_parameter('rgbd_topic').value
        if input_source not in ('realsense', 'webcam'):
            raise ValueError('input_source must be realsense or webcam.')
        if (not isfinite(self.block_side) or self.block_side < 0
                or not isfinite(block_height) or block_height < 0):
            raise ValueError('Block dimensions must be finite and non-negative.')
        if self.auto_platform and (
            input_source != 'realsense' or not self.grasp_frame or self.grasp_frame.startswith('/')
            or not 0 < self.top_tolerance < 0.02
        ):
            raise ValueError('Automatic platform requires RealSense and a valid frame/tolerance.')
        if self.grasp_frame and not self.auto_platform and (
            input_source != 'realsense' or not isfinite(self.top_z)
            or self.block_side <= 0 or not 0 < self.top_tolerance < block_height / 2
        ):
            raise ValueError('Grasp output requires RealSense, measured block size and height, '
                             'and a positive tolerance less than half the height.')

        self.bridge = CvBridge()
        self._webcam = None
        self.corner_publishers = {
            colour: self.create_publisher(PointStamped, f'~/{colour}_corner', 10)
            for colour in COLOUR_RANGES
        }
        self.corner_set_publishers = {
            colour: self.create_publisher(PointCloud2, f'~/{colour}_corners', 1)
            for colour in COLOUR_RANGES
        }
        self.image_publisher = self.create_publisher(Image, '~/image_annotated', 1)
        self.grasp_publishers = {
            colour: self.create_publisher(PoseStamped, f'~/{colour}_grasp_pose', 1)
            for colour in COLOUR_RANGES if self.grasp_frame
        }
        self.orientation_publishers = {
            colour: self.create_publisher(QuaternionStamped, f'~/{colour}_orientation', 1)
            for colour in self.grasp_publishers
        }
        if input_source == 'webcam':
            self._start_webcam()
        else:
            topic = self.get_parameter('image_topic').value
            use_depth = self.get_parameter('use_aligned_depth').value
            if self.grasp_frame or self.rgbd_topic or use_depth:
                self._start_depth(topic)
            else:
                camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
                self.subscription = self.create_subscription(
                    Image, topic, self._on_image, camera_qos
                )
            self.get_logger().info(f'Detecting visible coloured block corners on {topic}')

    def _start_depth(self, colour_topic):
        if self.auto_platform:
            from tf2_ros import TransformBroadcaster

            self.platform_broadcaster = TransformBroadcaster(self)
        elif self.grasp_frame:
            from tf2_ros import Buffer, TransformException, TransformListener

            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.transform_exception = TransformException
        if self.rgbd_topic:
            from realsense2_camera_msgs.msg import RGBD

            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self.rgbd_sub = self.create_subscription(RGBD, self.rgbd_topic, self._on_rgbd, qos)
            self.get_logger().info(f'Using camera-paired RGBD on {self.rgbd_topic}')
            return

        self._pending_colour = None
        self._depth_frames = deque(maxlen=4)
        qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        depth_topic = self.get_parameter('depth_topic').value
        self.colour_sub = self.create_subscription(Image, colour_topic, self._on_colour, qos)
        self.depth_sub = self.create_subscription(Image, depth_topic, self._on_depth, qos)
        self.depth_timer = self.create_timer(
            0.005, self._flush_colour, clock=Clock(clock_type=ClockType.STEADY_TIME)
        )
        info_topic = self.get_parameter('camera_info_topic').value
        self.info_sub = self.create_subscription(CameraInfo, info_topic, self._on_camera_info, qos)
        self.get_logger().info(f'Synchronising colour with {depth_topic}')

    def _on_rgbd(self, message):
        self.camera_info = message.rgb_camera_info
        self._on_image(message.rgb, message.depth)

    def _on_camera_info(self, message):
        self.camera_info = message

    def _on_colour(self, message):
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        self._pending_colour = (message, stamp, monotonic() + 0.016)
        self._flush_colour()

    def _on_depth(self, message):
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        self._depth_frames.append((stamp, message))
        self._flush_colour()

    def _flush_colour(self):
        if self._pending_colour is None:
            return
        image, stamp, deadline = self._pending_colour
        match = min(
            range(len(self._depth_frames)),
            key=lambda i: abs(self._depth_frames[i][0] - stamp),
            default=None,
        )
        gap = float('inf') if match is None else abs(self._depth_frames[match][0] - stamp)
        if gap > 4_000_000 and monotonic() < deadline:
            return
        self._pending_colour = None
        depth = None
        if stamp > 0 and gap <= 15_000_000:
            _, depth = self._depth_frames[match]
            del self._depth_frames[match]
        elif self._depth_frames:
            self.depth_status = 'Yaw: colour/depth timestamps differ'
        else:
            self.depth_status = 'Yaw waiting for aligned depth'
        self._on_image(image, depth)

    def _start_webcam(self):
        index = self.get_parameter('webcam_index').value
        fps = self.get_parameter('webcam_fps').value
        if index < 0 or fps <= 0:
            raise ValueError('webcam_index must be non-negative and webcam_fps positive.')

        capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        try:
            if not capture.isOpened():
                raise RuntimeError(
                    f'Cannot open webcam /dev/video{index}. Check the device index '
                    'and close other applications that are using the camera.'
                )
            if self.get_parameter('webcam_mjpeg').value:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            capture.set(cv2.CAP_PROP_FPS, fps)
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.create_timer(1.0 / fps, self._on_webcam_frame)
        except Exception:
            capture.release()
            raise

        self._webcam = capture
        self.get_logger().info(f'Detecting visible coloured block corners on webcam {index}')

    def _on_webcam_frame(self):
        success, frame = self._webcam.read()
        if not success or frame is None or frame.size == 0:
            self.get_logger().warning(
                'Webcam did not return a frame. Check the camera and webcam_index.',
                throttle_duration_sec=5.0,
            )
            return

        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = 'webcam_optical_frame'
        self._process_frame(frame, header)

    def _on_image(self, message, depth_message=None):
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().warning(f'Cannot read camera image: {error}')
            return

        depth = None
        if depth_message is not None:
            if (depth_message.encoding in ('16UC1', '32FC1')
                    and depth_message.header.frame_id == message.header.frame_id):
                try:
                    image = self.bridge.imgmsg_to_cv2(
                        depth_message, desired_encoding='passthrough'
                    )
                    if image.shape == frame.shape[:2]:
                        depth = DepthFrame(image, depth_message.encoding)
                except CvBridgeError:
                    pass
            if depth is None:
                self.depth_status = 'Yaw: check aligned depth frame/size/encoding'
                self.get_logger().warning(
                    'Colour and depth do not share resolution, frame or supported depth encoding.',
                    throttle_duration_sec=5.0,
                )

        fit_grasp = None
        angle_status = ''
        platform = None
        fit_status = {}
        intrinsics = (
            self._get_intrinsics(message.header.frame_id, frame.shape[:2])
            if depth is not None else None
        )
        if self.grasp_frame:
            if depth is None:
                angle_status = self.depth_status
            elif intrinsics is None:
                angle_status = 'Yaw waiting for colour CameraInfo'
            elif self.auto_platform:
                platform, angle_status = self._update_platform(
                    depth, frame, message.header, intrinsics,
                )
                if platform is not None:
                    rotation = platform.rotation
                    calibration = (*intrinsics, rotation, -rotation @ platform.origin)

                    def fit_auto(image, box, bounds):
                        pose, status = depth.automatic_top_face(
                            image, box, bounds, calibration, platform.extent,
                            self.block_side, self.block_height, self.top_tolerance, platform.lower,
                        )
                        fit_status[bounds] = status
                        return pose

                    fit_grasp = fit_auto
            else:
                calibration = self._grasp_calibration(message.header, intrinsics)
                if calibration is None:
                    angle_status = 'Yaw waiting for camera-to-platform TF'
                else:
                    angle_status = f'Yaw in {self.grasp_frame}'
                    fit_grasp = partial(
                        depth.top_face, calibration=calibration, top_z=self.top_z,
                        side=self.block_side, tolerance=self.top_tolerance,
                    )
        elif self.show_image_angle:
            angle_status = 'Image angle only'

        focal_lengths = None if intrinsics is None else (intrinsics[0][0, 0], intrinsics[0][1, 1])
        self._process_frame(
            frame, message.header, depth, fit_grasp, focal_lengths, angle_status,
            platform, fit_status,
        )

    def _get_intrinsics(self, frame_id, shape):
        info = self.camera_info
        if info is None:
            return None
        key = (
            frame_id, shape, info.header.frame_id, info.height, info.width,
            info.distortion_model, tuple(info.k), tuple(info.d),
        )
        if key != self.intrinsics_key:
            self.intrinsics_key = key
            self.intrinsics = camera_intrinsics(info, frame_id, shape)
        return self.intrinsics

    def _update_platform(self, depth, frame, header, intrinsics):
        if self.intrinsics_key != self.platform_camera_key:
            self.platform_camera_key = self.intrinsics_key
            self.platform_tracker = PlatformTracker(
                intrinsics, frame.shape[:2], self.platform_search_roi,
            )
        platform = self.platform_tracker.update(depth, monotonic(), frame)
        if platform is None:
            return None, self.platform_tracker.status
        if platform is not self.platform_lock:
            self.platform_lock = platform
            for track in self.tracks.values():
                track.reset_grasp()
            width, length = platform.extent - platform.lower
            self.get_logger().info(
                f'Platform locked as {self._platform_frame()} '
                f'({width:.3f} x {length:.3f} m visible).'
            )
        transform = TransformStamped()
        transform.header = header
        transform.child_frame_id = self._platform_frame()
        t, q = transform.transform.translation, transform.transform.rotation
        t.x, t.y, t.z = map(float, platform.origin)
        q.x, q.y, q.z, q.w = map(float, self.platform_tracker.quaternion)
        self.platform_broadcaster.sendTransform(transform)
        return platform, self.platform_tracker.status

    def _platform_frame(self):
        if self.auto_platform and self.platform_lock is not None and self.platform_lock.front_only:
            return f'{self.grasp_frame}_front'
        return self.grasp_frame

    def _grasp_calibration(self, header, intrinsics):
        matrix, distortion = intrinsics
        try:
            transform = self.tf_buffer.lookup_transform(
                self.grasp_frame, header.frame_id, Time.from_msg(header.stamp)
            ).transform
        except self.transform_exception as error:
            self.get_logger().warning(f'Waiting for camera-to-platform TF: {error}',
                                      throttle_duration_sec=5.0)
            return None
        q, t = transform.rotation, transform.translation
        translation = np.array([t.x, t.y, t.z])
        try:
            rotation = rotation_matrix((q.x, q.y, q.z, q.w))
        except ValueError:
            return None
        if not np.isfinite(translation).all():
            return None
        return matrix, distortion, rotation, translation

    def _process_frame(
        self, frame, header, depth=None, fit_grasp=None, focal_lengths=None, angle_status='',
        platform=None, fit_status=None,
    ):
        now = monotonic()
        priors = {
            colour: box for colour, track in self.tracks.items()
            if (box := track.prior_box(now)) is not None
        }
        polygon = None if platform is None else platform.pixels.astype(np.float32)
        detections = detect_blocks(
            frame, self.min_block_area, self.max_box_fraction, self.search_width,
            self.workspace_roi, depth, fit_grasp, priors, self.block_side, focal_lengths, polygon,
        )
        tracked = {}
        height, width = frame.shape[:2]
        for colour, publisher in self.corner_set_publishers.items():
            block = detections.get(colour)
            pixels = ()
            if block is not None and colour not in self.tracks:
                self.tracks[colour] = BlockTrack(stabilise=self.auto_platform)
            track = self.tracks.get(colour)
            if track is not None and track.accepts(block.box if block is not None else None, now):
                pixels, image_yaw, pose = track.update(block)
                pixels = [(x, y) for x, y in pixels if 0 <= x < width and 0 <= y < height]
                if pixels or not self.auto_platform:
                    recent = None
                    if self.auto_platform and platform is not None and len(pixels) >= 3:
                        recent = track.preview_grasp(now)
                    tracked[colour] = (block.box, pixels, image_yaw, pose or recent, pose is None)
                if pose is not None and len(pixels) >= 3:
                    self._publish_grasp(colour, header, pose)

            if publisher.get_subscription_count():
                points = [(float(x), float(y), 0.0) for x, y in pixels]
                publisher.publish(create_cloud_xyz32(header, points))
            point_publisher = self.corner_publishers[colour]
            if pixels and point_publisher.get_subscription_count():
                point = PointStamped()
                point.header = header
                point.point.x, point.point.y = map(float, pixels[0])
                point_publisher.publish(point)

        if self.image_publisher.get_subscription_count():
            annotated = self._draw_preview(
                frame, tracked, angle_status, platform, fit_status or {},
            )
            overlay = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            overlay.header = header
            self.image_publisher.publish(overlay)

    def _publish_grasp(self, colour, image_header, estimate):
        pose = PoseStamped()
        pose.header.stamp = image_header.stamp
        pose.header.frame_id = self._platform_frame()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = estimate.centre
        pose.pose.orientation.z = sin(estimate.yaw / 2)
        pose.pose.orientation.w = cos(estimate.yaw / 2)

        orientation = QuaternionStamped()
        orientation.header = pose.header
        orientation.quaternion = pose.pose.orientation

        self.grasp_publishers[colour].publish(pose)
        self.orientation_publishers[colour].publish(orientation)

    def destroy_node(self):
        """Release the webcam and destroy the ROS node."""
        if self._webcam is not None:
            self._webcam.release()
            self._webcam = None
        return super().destroy_node()

    def _draw_preview(self, frame, tracked, angle_status, platform, fit_status):
        height, width = frame.shape[:2]
        if 0 < self.preview_width < width:
            preview_height = max(1, round(height * self.preview_width / width))
            annotated = cv2.resize(
                frame, (self.preview_width, preview_height), interpolation=cv2.INTER_LINEAR
            )
        else:
            annotated = frame.copy()
        scale_x = annotated.shape[1] / width
        scale_y = annotated.shape[0] / height
        if platform is not None:
            outline = (platform.pixels * (scale_x, scale_y)).round().astype(np.int32)
            origin = (platform.origin_pixel * (scale_x, scale_y)).round().astype(np.int32)
            if platform.front_only:
                cv2.line(annotated, tuple(outline[0]), tuple(outline[1]), (255, 220, 30), 2)
                axes = ((outline[1], '+X'), ((outline[2] + outline[3]) // 2, '+Y'))
            else:
                cv2.polylines(annotated, [outline], True, (255, 220, 30), 1)
                axes = ((outline[1], '+X'), (outline[3], '+Y'))
            for endpoint, name in axes:
                arrow = origin + (0.32 * (endpoint - origin)).astype(np.int32)
                cv2.arrowedLine(annotated, tuple(origin), tuple(arrow), (255, 220, 30), 2)
                self._draw_label(annotated, name, tuple(arrow))
        if angle_status:
            self._draw_label(annotated, angle_status, (6, 16))
        for row, (colour, data) in enumerate(tracked.items(), start=1):
            box, points, image_yaw, pose, held = data
            display_points = [
                (int((x + 0.5) * scale_x), int((y + 0.5) * scale_y)) for x, y in points
            ]
            for x, y in display_points:
                cv2.circle(annotated, (x, y), 4, (0, 0, 0), 3)
                cv2.circle(annotated, (x, y), 4, (255, 255, 255), 1)
            anchor_x, anchor_y = (int(box[0] * scale_x), int(box[1] * scale_y))
            self._draw_label(annotated, colour, (anchor_x, max(14, anchor_y - 5)))
            caption = f'{colour} {len(points)}'
            if pose is not None:
                x, y, _ = pose.centre
                caption += f'  yaw {degrees(pose.yaw):+.1f}deg'
                if platform is not None:
                    xy_label = 'local XY' if platform.front_only else 'XY'
                    caption += f'  {xy_label} {100*x:.1f}, {100*y:.1f} cm'
                    if held:
                        caption += ' checking'
                    elif fit_status.get(COLOUR_RANGES[colour]) == 'side':
                        caption += ' side'
            else:
                if self.auto_platform:
                    reason = fit_status.get(COLOUR_RANGES[colour])
                    if reason:
                        caption += f'  yaw: {"confirming" if reason == "side" else reason}'
                else:
                    if self.show_image_angle and len(points) >= 3:
                        caption += f'  img {degrees(image_yaw):+.1f}deg'
                    if self.grasp_frame and angle_status.startswith('Yaw in'):
                        caption += '  yaw pending'
            self._draw_label(annotated, caption, (6, 16 + 17 * row))

        return annotated

    @staticmethod
    def _draw_label(image, caption, point):
        cv2.putText(image, caption, point, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
        cv2.putText(image, caption, point, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def main(args=None):
    """Run the Harris corner detector until ROS shuts down."""
    # Small block regions do not benefit from starting OpenCV worker threads.
    cv2.setNumThreads(1)
    rclpy.init(args=args)
    node = None
    try:
        node = HarrisCornerNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
