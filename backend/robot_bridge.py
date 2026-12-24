"""Unitree Go2 robot bridge — not included in the public release.

The robot-scout stack (Go2 WebRTC bridge, perception-driven scan controller,
lidar/vision fusion, field-row perception) is part of a forthcoming paper and
will be released with it. This stub keeps the backend importable: the
dashboard, the three-stage diagnosis cascade, scout-run reports and the mobile
app all work without a robot; only "Connect Aggie" reports that the robot
integration is unavailable.
"""


class RobotBridge:
    running = False
    scout_map = None

    def __init__(self, *callbacks):
        self.callbacks = callbacks

    async def start(self, mode="ap", ip="192.168.12.1"):
        raise RuntimeError("Go2 robot integration is not part of the public release")

    async def stop(self):
        pass

    def status(self):
        return {"connected": False, "note": "robot integration not included in public release"}

    def set_lidar_plants(self, plants):
        pass
