"""Publish Harris corners and an annotated RealSense colour image."""

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PointStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32

from .harris_corners import COLOUR_RANGES, detect_block_corners


class HarrisCornerNode(Node):
    """Publish the visible corners of each colour in image-pixel coordinates."""

    def __init__(self):
        """Read detection parameters and connect the ROS topics."""
        super().__init__('harris_corner_node')
        self.declare_parameter('image_topic', '/camera/camera/color/image_raw')
        self.declare_parameter('min_block_area', 150.0)
        self.declare_parameter('max_box_fraction', 0.10)
        self.declare_parameter('search_width', 320)
        self.declare_parameter('preview_width', 640)

        self.min_block_area = self.get_parameter('min_block_area').value
        self.max_box_fraction = self.get_parameter('max_box_fraction').value
        self.search_width = self.get_parameter('search_width').value
        self.preview_width = self.get_parameter('preview_width').value
        if self.min_block_area <= 0 or not 0 < self.max_box_fraction <= 1:
            raise ValueError(
                'min_block_area must be positive and '
                'max_box_fraction must be in (0, 1].'
            )
        if self.search_width < 32 or self.preview_width < 0:
            raise ValueError('search_width must be at least 32 and preview_width at least 0.')

        self.bridge = CvBridge()
        self.corner_publishers = {
            colour: self.create_publisher(PointStamped, f'~/{colour}_corner', 10)
            for colour in COLOUR_RANGES
        }
        self.corner_set_publishers = {
            colour: self.create_publisher(PointCloud2, f'~/{colour}_corners', 1)
            for colour in COLOUR_RANGES
        }
        self.image_publisher = self.create_publisher(Image, '~/image_annotated', 1)
        topic = self.get_parameter('image_topic').value
        camera_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(
            Image, topic, self._on_image, camera_qos
        )
        self.get_logger().info(f'Detecting visible coloured block corners on {topic}')

    def _on_image(self, message):
        try:
            frame = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        except CvBridgeError as error:
            self.get_logger().warning(f'Cannot read camera image: {error}')
            return

        corners = detect_block_corners(
            frame, self.min_block_area, self.max_box_fraction, self.search_width
        )
        for colour, publisher in self.corner_set_publishers.items():
            pixels = corners.get(colour, ())
            points = [(float(x), float(y), 0.0) for x, y in pixels]
            publisher.publish(create_cloud_xyz32(message.header, points))

            if points:
                point = PointStamped()
                point.header = message.header
                point.point.x, point.point.y, point.point.z = points[0]
                self.corner_publishers[colour].publish(point)

        if self.image_publisher.get_subscription_count():
            annotated = self._draw_preview(frame, corners)
            overlay = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            overlay.header = message.header
            self.image_publisher.publish(overlay)

    def _draw_preview(self, frame, corners):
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
        for colour, points in corners.items():
            display_points = [
                (int((x + 0.5) * scale_x), int((y + 0.5) * scale_y)) for x, y in points
            ]
            for x, y in display_points:
                cv2.circle(annotated, (x, y), 4, (0, 0, 0), 3)
                cv2.circle(annotated, (x, y), 4, (255, 255, 255), 1)
            anchor_x, anchor_y = min(display_points, key=lambda point: point[1])
            label = (max(0, anchor_x - 18), max(15, anchor_y - 8))
            caption = f'{colour} {len(points)}'
            cv2.putText(annotated, caption, label, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 3)
            cv2.putText(annotated, caption, label, cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1)

        return annotated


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
