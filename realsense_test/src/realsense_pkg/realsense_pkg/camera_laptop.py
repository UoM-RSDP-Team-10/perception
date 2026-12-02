from time import perf_counter
from itertools import combinations
import cv2
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


KERNEL = np.ones((3, 3), np.uint8)
MAX_VISIBLE_CORNERS = 7
MAX_REGION_SIDE = 88

def decode_image(msg, bgr=False):
    """Decode ROS Image without cv_bridge's compiled NumPy interface."""
    formats = {'bgr8': (np.uint8, 3), 'rgb8': (np.uint8, 3),
               'bgra8': (np.uint8, 4), 'rgba8': (np.uint8, 4),
               'mono8': (np.uint8, 1), '8UC1': (np.uint8, 1),
               '16UC1': (np.uint16, 1), '32FC1': (np.float32, 1)}
    if msg.encoding not in formats:
        raise ValueError(f'Unsupported image encoding: {msg.encoding}')
    dtype, channels = formats[msg.encoding]
    dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    width_bytes = msg.width * channels * dtype.itemsize
    if msg.step < width_bytes:
        raise ValueError('Invalid image row stride')
    rows = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)
    shape = (msg.height, msg.width) if channels == 1 else (msg.height, msg.width, channels)
    image = rows[:, :width_bytes].copy().view(dtype).reshape(shape)
    image = image.astype(dtype.newbyteorder('='), copy=False)
    if not bgr:
        return image
    if msg.encoding == 'bgr8':
        return image
    conversions = {'rgb8': cv2.COLOR_RGB2BGR, 'bgra8': cv2.COLOR_BGRA2BGR,
                   'rgba8': cv2.COLOR_RGBA2BGR, 'mono8': cv2.COLOR_GRAY2BGR,
                   '8UC1': cv2.COLOR_GRAY2BGR}
    if msg.encoding not in conversions:
        raise ValueError(f'Not a supported colour encoding: {msg.encoding}')
    return cv2.cvtColor(image, conversions[msg.encoding])


def _add_image_corners(region, silhouette, near_vertices, points, distance):
    # Intensity can reveal a face junction or a weak silhouette vertex.
    grey = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    response = cv2.cornerHarris(grey, blockSize=7, ksize=3, k=0.04)
    reference = cv2.dilate(silhouette, KERNEL, iterations=2)
    _, strongest, _, _ = cv2.minMaxLoc(response, mask=reference)
    threshold = max(1e-7, strongest * 0.012)

    interior = cv2.erode(silhouette, KERNEL, iterations=3)
    near_outline = cv2.bitwise_and(near_vertices, reference)
    eligible = cv2.bitwise_or(interior, near_outline)
    peaks = cv2.compare(response, cv2.dilate(response, KERNEL), cv2.CMP_EQ)
    candidates = cv2.bitwise_and(eligible, peaks)
    candidates[:2] = candidates[-2:] = 0
    candidates[:, :2] = candidates[:, -2:] = 0
    for point in points:
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)

    while len(points) < MAX_VISIBLE_CORNERS:
        _, score, _, point = cv2.minMaxLoc(response, mask=candidates)
        if score < threshold:
            break
        points.append(point)
        cv2.circle(candidates, point, distance, 0, cv2.FILLED)


class CubePoseNode(Node):
    """Experimental colour/depth cube yaw estimator for a near-horizontal D435i."""

    def __init__(self):
        super().__init__('cube_pose_node')
        self.declare_parameter('color_topic', '/image_raw')
        self.declare_parameter('depth_topic', '/camera/camera/aligned_depth_to_color/image_raw')
        self.declare_parameter('info_topic', '/camera_info')
        self.declare_parameter('camera_down_tilt_deg', 0.0)
        self.declare_parameter('max_stamp_difference_sec', 0.12)
        self.declare_parameter('min_contour_area', 450.0)
        self.declare_parameter('roi_bottom_fraction', 1.0)
        self.declare_parameter('yaw_smoothing_frames', 8)
        self.declare_parameter('min_depth_m', 0.18)
        self.declare_parameter('max_depth_m', 3.0)
        self.declare_parameter('ransac_threshold_m', 0.006)
        self.declare_parameter('min_plane_inliers', 75)
        self.declare_parameter('max_points', 5000)
        self.declare_parameter('ransac_iterations', 400)
        self.declare_parameter('bin_recess_threshold_m', 0.04)
        self.declare_parameter('min_front_plane_fraction', 0.2)
        self.declare_parameter('max_vertical_normal', 0.25)
        self.declare_parameter('square_tolerance', 0.2)
        self.declare_parameter('corner_percentile', 2.0)
        self.rng = np.random.default_rng(1234)
        self.yaw_history = {name: deque(maxlen=int(self.get_parameter('yaw_smoothing_frames').value)) for name in ('BLUE', 'YELLOW', 'GREEN')}
        self.declare_parameter('yaw_method', 'compare')
        self.declare_parameter('harris_depth_radius', 4)
        self.declare_parameter('harris_edge_vertical_fraction', 0.20)
        self.declare_parameter('harris_angle_tolerance_deg', 15.0)
        self.harris_history = {name: deque(maxlen=int(self.get_parameter('yaw_smoothing_frames').value)) for name in self.yaw_history}
        self.K = None
        self.depth = None
        self.depth_stamp = None
        self.depth_encoding = None
        self.colors = {
            'BLUE': ((90, 50, 35), (135, 255, 255), (255, 0, 0)),
            'YELLOW': ((20, 80, 80), (35, 255, 255), (0, 255, 255)),
            'GREEN': ((36, 50, 40), (85, 255, 255), (0, 255, 0)),
        }
        self.kernel = np.ones((5, 5), np.uint8)
        self.create_subscription(Image, self.get_parameter('depth_topic').value, self.depth_cb, 10)
        self.create_subscription(CameraInfo, self.get_parameter('info_topic').value, self.info_cb, 10)
        self.create_subscription(Image, self.get_parameter('color_topic').value, self.color_cb, 10)
        self.get_logger().info('Cube pose node running; aligned depth required only for 3D estimates.')

    @staticmethod
    def stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def info_cb(self, msg):
        self.K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

    def depth_cb(self, msg):
        try:
            raw = decode_image(msg)
            if msg.encoding == '16UC1':
                self.depth = raw.astype(np.float32) * 0.001
            elif msg.encoding == '32FC1':
                self.depth = raw.astype(np.float32)
            else:
                self.get_logger().warn(f'Unsupported depth encoding: {msg.encoding}', throttle_duration_sec=5.0)
                return
            self.depth_stamp = self.stamp(msg)
        except Exception as exc:
            self.get_logger().warn(f'Depth conversion failed: {exc}', throttle_duration_sec=5.0)

    def plane_ransac(self, points):
        """Return normal, inlier mask, and inlier count for a plane."""
        if len(points) < 3:
            return None
        threshold = float(self.get_parameter('ransac_threshold_m').value)
        iterations = int(self.get_parameter('ransac_iterations').value)
        best = np.zeros(len(points), dtype=bool)
        for _ in range(iterations):
            idx = self.rng.choice(len(points), 3, replace=False)
            a, b, c = points[idx]
            n = np.cross(b - a, c - a)
            length = np.linalg.norm(n)
            if length < 1e-8:
                continue
            n /= length
            mask = np.abs((points - a) @ n) < threshold
            if mask.sum() > best.sum():
                best = mask
        if best.sum() < int(self.get_parameter('min_plane_inliers').value):
            return None
        # Refit the winning plane and re-evaluate its inliers.
        for _ in range(3):
            subset = points[best]
            if len(subset) < 3:
                return None
            centroid = subset.mean(axis=0)
            _, _, vh = np.linalg.svd(subset - centroid, full_matrices=False)
            normal = vh[-1]
            normal /= max(np.linalg.norm(normal), 1e-12)
            best = np.abs((points - centroid) @ normal) < threshold
        if best.sum() < int(self.get_parameter('min_plane_inliers').value):
            return None
        subset = points[best]
        centroid = subset.mean(axis=0)
        _, _, vh = np.linalg.svd(subset - centroid, full_matrices=False)
        normal = vh[-1]
        normal /= max(np.linalg.norm(normal), 1e-12)
        return normal, best, int(best.sum())

    def extract_points(self, contour, depth):
        mask = np.zeros(depth.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, thickness=-1)
        # Avoid pixels at silhouette boundaries, which often contain background depth.
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        valid = ((mask > 0) & np.isfinite(depth) &
                 (depth >= float(self.get_parameter('min_depth_m').value)) &
                 (depth <= float(self.get_parameter('max_depth_m').value)))
        ys, xs = np.where(valid)
        if len(xs) < 90:
            return None, None
        # Sample across the whole object, not only the centre.
        max_points = int(self.get_parameter('max_points').value)
        if len(xs) > max_points:
            indices = self.rng.choice(len(xs), max_points, replace=False)
            xs, ys = xs[indices], ys[indices]
        z = depth[ys, xs].astype(np.float64)
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        points = np.column_stack(((xs - cx) * z / fx, (ys - cy) * z / fy, z))
        return points, float(np.median(z))

    def estimate_yaw(self, points):
        """Select one front-facing vertical plane and estimate modulo-90 yaw."""
        if points is None:
            return None, 0, None
        tilt = np.deg2rad(float(self.get_parameter('camera_down_tilt_deg').value))
        x, up, forward = points[:, 0], -points[:, 1], points[:, 2]
        level = np.column_stack((x,
                                 np.cos(tilt) * up - np.sin(tilt) * forward,
                                 np.sin(tilt) * up + np.cos(tilt) * forward))
        remaining = level.copy()
        candidates = []
        total = len(level)
        for _ in range(3):
            result = self.plane_ransac(remaining)
            if result is None:
                break
            normal, inliers, count = result
            plane_points = remaining[inliers]
            remaining = remaining[~inliers]
            if count < total * float(self.get_parameter('min_front_plane_fraction').value):
                continue
            if abs(normal[1]) > float(self.get_parameter('max_vertical_normal').value):
                continue
            # Choose the normal sign so corner labels run left to right.
            if normal[2] < 0:
                normal = -normal
            candidates.append((abs(normal[2]), count, normal, plane_points))
        if not candidates:
            return None, 0, None
        _, _, normal, plane_points = max(candidates, key=lambda item: (item[0], item[1]))
        yaw = np.degrees(np.arctan2(normal[0], normal[2])) % 90.0
        corners = self.extract_front_corners(plane_points, normal)
        return float(yaw), 1, corners

    def extract_front_corners(self, points, normal):
        """Estimate square corners from the fitted plane's inlier extents."""
        if points is None or len(points) < 4:
            return None
        centre = points.mean(axis=0)
        vertical = np.array([0.0, 1.0, 0.0])
        horizontal = np.cross(vertical, normal)
        norm = np.linalg.norm(horizontal)
        if norm < 1e-8:
            return None
        horizontal /= norm
        vertical = np.cross(normal, horizontal)
        vertical /= np.linalg.norm(vertical)
        relative = points - centre
        u, v = relative @ horizontal, relative @ vertical
        p = float(np.clip(self.get_parameter('corner_percentile').value, 0, 49))
        u_min, u_max = np.percentile(u, [p, 100 - p])
        v_min, v_max = np.percentile(v, [p, 100 - p])
        width, height = u_max - u_min, v_max - v_min
        if min(width, height) < 1e-6:
            return None
        error = abs(width - height) / max(width, height)
        if error > float(self.get_parameter('square_tolerance').value):
            return None
        return np.array([
            centre + u_min * horizontal + v_max * vertical,
            centre + u_max * horizontal + v_max * vertical,
            centre + u_max * horizontal + v_min * vertical,
            centre + u_min * horizontal + v_min * vertical,
        ])

    def draw_front_corners(self, frame, corners):
        if corners is None or self.K is None:
            return
        tilt = np.deg2rad(float(self.get_parameter('camera_down_tilt_deg').value))
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        pixels = []
        for x, y, z in corners:
            up = np.cos(tilt) * y + np.sin(tilt) * z
            forward = -np.sin(tilt) * y + np.cos(tilt) * z
            if forward <= 0:
                return
            pixels.append([round(fx * x / forward + cx),
                           round(-fy * up / forward + cy)])
        pixels = np.asarray(pixels, dtype=np.int32)
        cv2.polylines(frame, [pixels], True, (0, 255, 255), 2)
        for label, (u, v) in zip('ABCD', pixels):
            cv2.circle(frame, (int(u), int(v)), 5, (0, 0, 255), -1)
            cv2.putText(frame, label, (int(u) + 5, int(v) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def detect_harris_corners(self, frame, contour):
        """Adapt teammate's silhouette + intensity Harris detector to our contour."""
        x, y, w, h = cv2.boundingRect(contour)
        left, top = max(0, x-6), max(0, y-6)
        right, bottom = min(frame.shape[1], x+w+6), min(frame.shape[0], y+h+6)
        region = frame[top:bottom, left:right]
        silhouette = np.zeros(region.shape[:2], np.uint8)
        cv2.drawContours(silhouette, [contour - np.array([left, top], np.int32)], 0, 255, -1)
        original = silhouette.shape
        scale = min(1.0, MAX_REGION_SIDE / max(original))
        if scale < 1:
            dims = tuple(max(1, round(v*scale)) for v in original[::-1])
            region = cv2.resize(region, dims, interpolation=cv2.INTER_AREA)
            silhouette = cv2.resize(silhouette, dims, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs or min(silhouette.shape) < 7:
            return []
        hull = cv2.convexHull(max(cs, key=cv2.contourArea))
        vertices = cv2.approxPolyDP(hull, 0.02*cv2.arcLength(hull, True), True)
        distance = max(4, round(0.12*min(w,h)*scale))
        candidates = np.zeros_like(silhouette)
        for vertex in vertices.reshape(-1,2):
            cv2.circle(candidates, tuple(map(int, vertex)), max(4,min(10,distance)), 255, -1)
        candidates[:2] = candidates[-2:] = 0
        candidates[:, :2] = candidates[:, -2:] = 0
        outline = cv2.goodFeaturesToTrack(cv2.GaussianBlur(silhouette,(3,3),0),
            maxCorners=MAX_VISIBLE_CORNERS, qualityLevel=0.009, minDistance=distance,
            mask=candidates, blockSize=5, useHarrisDetector=True, k=0.04)
        points = [] if outline is None else [tuple(map(int,q)) for q in outline.reshape(-1,2)]
        if len(points) < MAX_VISIBLE_CORNERS:
            _add_image_corners(region, silhouette, candidates, points, distance)
        sx, sy = original[1]/silhouette.shape[1], original[0]/silhouette.shape[0]
        return [(left+round((u+.5)*sx-.5), top+round((v+.5)*sy-.5)) for u,v in points]

    def estimate_harris_yaw(self, pixels, contour, depth):
        """Independent edge-based estimate; no plane fitting or RANSAC."""
        mask = np.zeros(depth.shape, np.uint8)
        cv2.drawContours(mask, [contour], 0, 255, -1)
        mask = cv2.erode(mask, KERNEL)
        r = max(1, int(self.get_parameter('harris_depth_radius').value))
        tilt = np.deg2rad(float(self.get_parameter('camera_down_tilt_deg').value))
        fx, fy = self.K[0,0], self.K[1,1]
        cx, cy = self.K[0,2], self.K[1,2]
        valid_points = []
        for u,v in pixels:
            l,t = max(0,u-r),max(0,v-r)
            rr,b = min(depth.shape[1],u+r+1),min(depth.shape[0],v+r+1)
            patch = depth[t:b,l:rr]
            good = (mask[t:b,l:rr]>0) & np.isfinite(patch) & (patch>=self.get_parameter('min_depth_m').value) & (patch<=self.get_parameter('max_depth_m').value)
            samples = patch[good]
            if len(samples)<3 or np.percentile(samples,90)-np.percentile(samples,10)>0.025:
                continue
            z = float(np.median(samples))
            x, up = (u-cx)*z/fx, -(v-cy)*z/fy
            valid_points.append(((u,v),np.array([x,np.cos(tilt)*up-np.sin(tilt)*z,np.sin(tilt)*up+np.cos(tilt)*z])))
        edges = []
        for (a,A),(b,B) in combinations(valid_points,2):
            d = B-A
            length = np.hypot(d[0],d[2])
            if length<0.012 or abs(d[1])>self.get_parameter('harris_edge_vertical_fraction').value*length:
                continue
            # Reject diagonals / pairs with an intervening detected corner.
            if any(np.linalg.norm(C-A)>0.004 and np.linalg.norm(C-B)>0.004 and
                   0.1 < np.dot(C-A,d)/np.dot(d,d) < 0.9 and
                   np.linalg.norm(np.cross(C-A,d))/np.linalg.norm(d)<0.005
                   for _,C in valid_points):
                continue
            # Check depth along the projected edge, rejecting unsupported diagonals.
            support = 0
            for f in (0.25,0.5,0.75):
                u,v = np.rint((1-f)*np.array(a)+f*np.array(b)).astype(int)
                if not (0<=u<depth.shape[1] and 0<=v<depth.shape[0]):
                    continue
                # Perspective-correct interpolation of optical depth.
                za = -np.sin(tilt)*A[1]+np.cos(tilt)*A[2]
                zb = -np.sin(tilt)*B[1]+np.cos(tilt)*B[2]
                expected = 1/((1-f)/za+f/zb)
                patch = depth[max(0,v-2):v+3,max(0,u-2):u+3]
                if np.any(np.isfinite(patch)&(patch>0)&(abs(patch-expected)<0.012)):
                    support += 1
            if support<2:
                continue
            angle = float(np.degrees(np.arctan2(-d[2],d[0]))%90)
            edges.append((angle,length,a,b))
        if len(edges)<2:
            return None, []
        tol = float(self.get_parameter('harris_angle_tolerance_deg').value)
        groups = [[e for e in edges if abs((e[0]-seed[0]+45)%90-45)<=tol] for seed in edges]
        group = max(groups,key=lambda g:(len(g),sum(e[1] for e in g)))
        if len(group)<2 or len(group)*2<=len(edges):
            return None, []
        phase = np.mean(np.exp(1j*np.deg2rad(4*np.array([e[0] for e in group]))))
        return float((np.rad2deg(np.angle(phase))/4)%90), [(e[2],e[3]) for e in group]

    def smooth_yaw(self, color_name, yaw, harris=False):
        """Circular smoothing for angles periodic every 90 degrees."""
        history = (self.harris_history if harris else self.yaw_history)[color_name]
        if yaw is None:
            history.clear()  # Do not keep stale estimates after losing tracking.
            return None
        history.append(float(yaw))
        phases = np.deg2rad(4.0 * np.asarray(history))
        resultant = np.mean(np.exp(1j * phases))
        if abs(resultant) < 0.4:
            return None
        return float((np.rad2deg(np.angle(resultant)) / 4.0) % 90.0)

    def rough_class(self, contour, depth):
        """Optional heuristic; NOT a reliable bin/block classifier."""
        if depth is None:
            return 'UNKNOWN'
        mask = np.zeros(depth.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, -1)
        inner = cv2.erode(mask, np.ones((11, 11), np.uint8), iterations=2)
        rim = cv2.subtract(cv2.erode(mask, np.ones((3, 3), np.uint8)), inner)
        good = np.isfinite(depth) & (depth > 0)
        a = depth[(inner > 0) & good]
        b = depth[(rim > 0) & good]
        if len(a) < 30 or len(b) < 30:
            return 'UNKNOWN'
        if np.median(a) - np.median(b) > float(self.get_parameter('bin_recess_threshold_m').value):
            return 'BIN?'
        return 'BLOCK?'

    def color_cb(self, msg):
        try:
            frame = decode_image(msg, bgr=True)
        except Exception as exc:
            self.get_logger().warn(f'Colour conversion failed: {exc}', throttle_duration_sec=5.0)
            return
        aligned = (self.depth is not None and self.K is not None and
                   self.depth.shape == frame.shape[:2] and self.depth_stamp is not None and
                   abs(self.stamp(msg) - self.depth_stamp) <=
                   float(self.get_parameter('max_stamp_difference_sec').value))
        depth = self.depth if aligned else None
        raw_frame = frame.copy()
        mode = self.get_parameter('yaw_method').value
        if mode not in ('harris', 'ransac', 'compare', 'auto'):
            self.get_logger().error('Invalid yaw_method', throttle_duration_sec=5.0)
            return
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Exclude the large blue pedestal's front face.
        # Adjust roi_bottom_fraction if a cube is clipped.
        roi_bottom = int(frame.shape[0] * float(self.get_parameter('roi_bottom_fraction').value))
        roi_bottom = int(np.clip(roi_bottom, 1, frame.shape[0]))
        cv2.line(frame, (0, roi_bottom), (frame.shape[1] - 1, roi_bottom), (255, 255, 255), 1)
        for name, (lower, upper, color) in self.colors.items():
            mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
            mask[roi_bottom:, :] = 0
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours if cv2.contourArea(c) >=
                        float(self.get_parameter('min_contour_area').value)]
            if len(contours) != 1 or depth is None:
                self.yaw_history[name].clear()
                self.harris_history[name].clear()
            for contour in contours:
                moments = cv2.moments(contour)
                if moments['m00'] == 0:
                    continue
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
                x, y, w, h = cv2.boundingRect(contour)
                cv2.drawContours(frame, [contour], -1, color, 2)
                cv2.circle(frame, (cx, cy), 4, color, -1)
                label = name
                if depth is None:
                    details = ['Depth unavailable: 3D yaw disabled']
                    if mode in ('harris', 'compare', 'auto'):
                        pixels = self.detect_harris_corners(raw_frame, contour)
                        for u, v in pixels:
                            cv2.circle(frame, (int(u), int(v)), 4, (255, 255, 255), 2)
                        details.append(f'Harris corners: {len(pixels)}')
                else:
                    points, z = self.extract_points(contour, depth)
                    kind = self.rough_class(contour, depth)
                    label = f'{name} {kind}'
                    details = []
                    hy = ry = None
                    if kind != 'BIN?':
                        if mode in ('harris', 'compare', 'auto'):
                            start = perf_counter()
                            pixels = self.detect_harris_corners(raw_frame, contour)
                            hy, edges = self.estimate_harris_yaw(pixels, contour, depth)
                            elapsed = (perf_counter()-start)*1000
                            for u,v in pixels:
                                cv2.circle(frame,(u,v),4,(255,255,255),2)
                            for a,b in edges:
                                cv2.line(frame,a,b,(255,255,0),2)
                            details.append(f'Harris: {hy:.1f} deg' if hy is not None else 'Harris: unavailable')
                            details[-1] += f' ({elapsed:.1f} ms)'
                        if mode in ('ransac','compare') or (mode=='auto' and hy is None):
                            start = perf_counter()
                            ry, faces, corners = self.estimate_yaw(points)
                            elapsed = (perf_counter()-start)*1000
                            self.draw_front_corners(frame,corners)
                            details.append(f'RANSAC: {ry:.1f} deg' if ry is not None else 'RANSAC: unavailable')
                            details[-1] += f' ({elapsed:.1f} ms)'
                        if hy is not None and ry is not None:
                            details.append(f'Difference: {abs((hy-ry+45)%90-45):.1f} deg')
                        if len(contours)==1:
                            hs = self.smooth_yaw(name,hy,harris=True)
                            rs = self.smooth_yaw(name,ry)
                            selected = hs if mode in ('harris','auto') and hs is not None else rs
                            if mode=='compare':
                                details.append('Smooth H/R: '+ '/'.join('--' if v is None else f'{v:.1f}' for v in (hs,rs)))
                            elif selected is not None:
                                details.append(f'Smoothed yaw: {selected:.1f} deg')
                    else:
                        self.yaw_history[name].clear()
                        self.harris_history[name].clear()
                        details.append('Yaw skipped: suspected bin')
                    if z is not None:
                        X = (cx - self.K[0, 2]) * z / self.K[0, 0]
                        Y = (cy - self.K[1, 2]) * z / self.K[1, 1]
                        details.append(f'X:{X:.2f} Y:{Y:.2f} Z:{z:.2f} m')
                cv2.putText(frame, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                for i, line in enumerate(details):
                    cv2.putText(frame, line, (x, min(frame.shape[0] - 10, y + h + 20 + i * 21)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2)
        cv2.imshow('Leo Rover | Colour + Cube Yaw', frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = CubePoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(e)

if __name__ == '__main__':
    main()