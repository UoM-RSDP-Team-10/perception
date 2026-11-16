import rclpy
import cv2
import numpy as np

from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge


class ColourDetectionNode(Node):

    def __init__(self):
        super().__init__('colour_detection_node')

        self.bridge = CvBridge()

        # ----------------------------------
        # Colour camera subscription
        # ----------------------------------

        self.declare_parameter(
            'image_topic',
            '/camera/camera/color/image_raw'
        )

        image_topic = self.get_parameter(
            'image_topic'
        ).value

        self.subscription = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            10
        )

        # ----------------------------------
        # Camera calibration subscription
        # ----------------------------------

        self.camera_matrix = None

        self.camera_info_subscription = self.create_subscription(
            CameraInfo,
            '/camera/camera/color/camera_info',
            self.camera_info_callback,
            10
        )

        # ----------------------------------
        # Depth image subscription
        # ----------------------------------

        self.depth_image = None
        self.depth_encoding = None

        self.depth_subscription = self.create_subscription(
            Image,
            '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_callback,
            10
        )

        # ----------------------------------
        # CLAHE configuration
        # ----------------------------------

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        # ----------------------------------
        # Morphological kernel
        # ----------------------------------

        self.kernel = np.ones(
            (5, 5),
            np.uint8
        )

        # Minimum contour area
        self.min_contour_area = 150

        self.get_logger().info(
            f'Subscribed to camera topic: {image_topic}'
        )

        self.get_logger().info(
            'Subscribed to aligned depth image'
        )

    # ----------------------------------
    # Camera calibration callback
    # ----------------------------------

    def camera_info_callback(self, msg):

        self.camera_matrix = msg.k

    # ----------------------------------
    # Depth callback
    # ----------------------------------

    def depth_callback(self, msg):

        try:

            self.depth_image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )

            self.depth_encoding = msg.encoding

        except Exception as e:

            self.get_logger().error(
                f'Depth conversion failed: {e}'
            )

    # ----------------------------------
    # Colour image callback
    # ----------------------------------

    def image_callback(self, ros_image):

        try:

            frame = self.bridge.imgmsg_to_cv2(
                ros_image,
                desired_encoding='bgr8'
            )

        except Exception as e:

            self.get_logger().error(
                f'Image conversion failed: {e}'
            )

            return

        # ----------------------------------
        # Convert BGR to HSV
        # ----------------------------------

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        # ----------------------------------
        # Improve brightness contrast
        # ----------------------------------

        h, s, v = cv2.split(hsv)

        v = self.clahe.apply(v)

        hsv = cv2.merge(
            (h, s, v)
        )

        # ----------------------------------
        # BLUE HSV thresholds only
        # ----------------------------------

        lower_blue = np.array([90, 50, 35])
        upper_blue = np.array([135, 255, 255])

        # ----------------------------------
        # Create blue mask
        # ----------------------------------

        mask_blue = cv2.inRange(
            hsv,
            lower_blue,
            upper_blue
        )

        # ----------------------------------
        # Remove noise and connect regions
        # ----------------------------------

        mask_blue = cv2.morphologyEx(
            mask_blue,
            cv2.MORPH_OPEN,
            self.kernel
        )

        mask_blue = cv2.morphologyEx(
            mask_blue,
            cv2.MORPH_CLOSE,
            self.kernel
        )

        # ----------------------------------
        # Find blue contours
        # ----------------------------------

        contours, _ = cv2.findContours(
            mask_blue,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        blue_bgr = (255, 0, 0)

        for contour in contours:

            area = cv2.contourArea(contour)

            if area <= self.min_contour_area:
                continue

            # ----------------------------------
            # Bounding rectangle
            # ----------------------------------

            x, y, w, h = cv2.boundingRect(
                contour
            )

            # ----------------------------------
            # Calculate object centre
            # ----------------------------------

            M = cv2.moments(contour)

            if M['m00'] == 0:
                continue

            cx = int(
                M['m10'] / M['m00']
            )

            cy = int(
                M['m01'] / M['m00']
            )

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                blue_bgr,
                2
            )

            # Draw object centre
            cv2.circle(
                frame,
                (cx, cy),
                5,
                blue_bgr,
                -1
            )

            # Display colour name
            cv2.putText(
                frame,
                'Blue',
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                blue_bgr,
                2
            )

            # ----------------------------------
            # Calculate distance
            # ----------------------------------

            distance = None

            if self.depth_image is not None:

                if (
                    self.depth_image.shape[:2]
                    == frame.shape[:2]
                ):

                    y1 = max(0, cy - 3)

                    y2 = min(
                        self.depth_image.shape[0],
                        cy + 4
                    )

                    x1 = max(0, cx - 3)

                    x2 = min(
                        self.depth_image.shape[1],
                        cx + 4
                    )

                    depth_region = self.depth_image[
                        y1:y2,
                        x1:x2
                    ]

                    # Depth in millimetres
                    if self.depth_encoding == '16UC1':

                        valid_depths = depth_region[
                            depth_region > 0
                        ].astype(np.float32) / 1000.0

                    # Depth in metres
                    elif self.depth_encoding == '32FC1':

                        valid_depths = depth_region[
                            np.isfinite(depth_region)
                            & (depth_region > 0)
                        ].astype(np.float32)

                    else:

                        valid_depths = np.array([])

                    if len(valid_depths) > 0:

                        distance = float(
                            np.median(valid_depths)
                        )

            # ----------------------------------
            # Calculate 3D coordinates
            # ----------------------------------

            if distance is not None:

                if self.camera_matrix is not None:

                    fx = self.camera_matrix[0]
                    fy = self.camera_matrix[4]

                    ppx = self.camera_matrix[2]
                    ppy = self.camera_matrix[5]

                    if fx > 0 and fy > 0:

                        X = (
                            (cx - ppx) * distance
                        ) / fx

                        Y = (
                            (cy - ppy) * distance
                        ) / fy

                        Z = distance

                        position_text = (
                            f'X:{X:.2f} '
                            f'Y:{Y:.2f} '
                            f'Z:{Z:.2f} m'
                        )

                    else:

                        position_text = (
                            'Invalid camera calibration'
                        )

                else:

                    position_text = (
                        f'Distance: {distance:.2f} m'
                    )

            else:

                position_text = 'Depth unavailable'

            # ----------------------------------
            # Display coordinates
            # ----------------------------------

            text_y = min(
                y + h + 20,
                frame.shape[0] - 10
            )

            cv2.putText(
                frame,
                position_text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                blue_bgr,
                2
            )

        # ----------------------------------
        # Display camera feed
        # ----------------------------------

        cv2.imshow(
            'Leo Rover Blue Detection',
            frame
        )

        cv2.waitKey(1)


def main(args=None):

    rclpy.init(args=args)

    node = ColourDetectionNode()

    try:

        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    except Exception as e:
        print(e)

    finally:

        node.destroy_node()

        cv2.destroyAllWindows()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
