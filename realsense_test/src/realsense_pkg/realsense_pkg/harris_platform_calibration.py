"""Set up a fixed lab platform frame from a rectangle on the grasping surface."""

from math import isfinite

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

from .grasp_geometry import camera_intrinsics, platform_pose


class PlatformCalibration(Node):
    """Publish a fixed TF after the operator clicks four known points."""

    window = 'Harris platform calibration'

    def __init__(self):
        """Prepare the colour inputs and the calibration window."""
        super().__init__('harris_platform_calibration')
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera/color/camera_info')
        self.declare_parameter('platform_frame', 'harris_platform')
        self.declare_parameter('reference_width_m', 0.297)
        self.declare_parameter('reference_height_m', 0.210)
        self.platform_frame = self.get_parameter('platform_frame').value
        self.width = self.get_parameter('reference_width_m').value
        self.height = self.get_parameter('reference_height_m').value
        if (not self.platform_frame or self.platform_frame.startswith('/')
                or not all(isfinite(d) and d > 0 for d in (self.width, self.height))):
            raise ValueError('Specify a TF frame name and positive dimensions in metres.')

        self.bridge = CvBridge()
        self.broadcaster = StaticTransformBroadcaster(self)
        self.image_message = None
        self.camera_info = None
        self.frozen = False
        self.published = False
        self.display = None
        self.calibration = None
        self.clicks = []
        self.status = 'Waiting for colour image and CameraInfo'
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.image_sub = self.create_subscription(
            Image, self.get_parameter('image_topic').value, self._on_image, qos
        )
        self.info_sub = self.create_subscription(
            CameraInfo, self.get_parameter('camera_info_topic').value, self._on_info, qos
        )
        cv2.namedWindow(self.window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window, self._on_click)
        self.create_timer(1 / 15, self._update_window)

    def _on_image(self, message):
        self.image_message = message

    def _on_info(self, message):
        self.camera_info = message

    def _update_window(self):
        if self.published:
            return
        if not self.frozen and self.image_message is not None:
            message = self.image_message
            try:
                image = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
            except CvBridgeError as error:
                self.get_logger().warning(str(error), throttle_duration_sec=5.0)
                return
            h, w = image.shape[:2]
            factor = min(1.0, 960 / w, 650 / h)
            display_width, display_height = round(w * factor), round(h * factor)
            self.display = cv2.resize(image, (display_width, display_height))
            self.scale_x, self.scale_y = w / display_width, h / display_height
            self.optical_frame = message.header.frame_id
            self.calibration = camera_intrinsics(self.camera_info, self.optical_frame, (h, w))
            status = 'Space: freeze   R: reset   Enter: publish   Q: quit'
            self.status = status if self.calibration is not None else 'Waiting for CameraInfo'

        if self.display is None:
            return
        view = self.display.copy()
        for number, (x, y) in enumerate(self.clicks, start=1):
            cv2.circle(view, (x, y), 4, (0, 255, 255), cv2.FILLED)
            cv2.putText(view, str(number), (x + 5, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2)
        # Use the console instructions too, so the paper can fill the preview.
        cv2.putText(view, self.status, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
        cv2.putText(view, self.status, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(self.window, view)
        key = cv2.waitKey(1) & 0xff
        if key == ord('q'):
            rclpy.shutdown()
        elif key == 32 and self.calibration is not None and not self.frozen:
            self.frozen = True
            self.status = 'Click O, +X, +X+Y, +Y'
        elif key == ord('r'):
            self.frozen = False
            self.clicks.clear()
        elif key in (10, 13) and len(self.clicks) == 4:
            self._publish_frame()

    def _on_click(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and self.frozen and len(self.clicks) < 4:
            self.clicks.append((x, y))
            if len(self.clicks) == 4:
                self.status = 'Enter: publish   R: start over'

    def _publish_frame(self):
        pixels = [
            ((x + 0.5) * self.scale_x - 0.5, (y + 0.5) * self.scale_y - 0.5)
            for x, y in self.clicks
        ]
        try:
            translation, quaternion, pixel_error = platform_pose(
                pixels, self.width, self.height, *self.calibration
            )
        except (ValueError, cv2.error) as error:
            self.status = 'Fit failed. Press R and try again.'
            self.get_logger().warning(str(error))
            return

        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = self.optical_frame
        transform.child_frame_id = self.platform_frame
        t, q = transform.transform.translation, transform.transform.rotation
        t.x, t.y, t.z = map(float, translation)
        q.x, q.y, q.z, q.w = map(float, quaternion)
        self.broadcaster.sendTransform(transform)
        self.published = True
        cv2.destroyWindow(self.window)
        self.get_logger().info(
            f'Platform TF ready: {self.optical_frame} -> {self.platform_frame}. '
            f'Max reprojection error {pixel_error:.2f} px. Keep this terminal running.'
        )


def main(args=None):
    """Run manual calibration until stopped, keeping the static TF available."""
    rclpy.init(args=args)
    node = None
    try:
        node = PlatformCalibration()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if not node.published:
                cv2.destroyAllWindows()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
