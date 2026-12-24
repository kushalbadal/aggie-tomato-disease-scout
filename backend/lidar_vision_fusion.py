"""Lidar/vision fusion — not included in the public release (see robot_bridge.py).

Pass-through stand-in so the backend runs camera-only.
"""


class LidarVisionFuser:
    def update_lidar_plants(self, plants):
        pass

    def fuse(self, detections, frame_w=None):
        return detections
