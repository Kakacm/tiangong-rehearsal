"""Joint speed limits in the Tiangong deployment URDF, in model joint order."""
import xml.etree.ElementTree as ET

import numpy as np

from .head import DEFAULT_NECK_URDF
from .kinematics import ARM_NAMES


def rated_speeds(path=DEFAULT_NECK_URDF):
    joints = {j.get("name"): j.find("limit") for j in ET.parse(path).getroot().findall("joint")}
    def rates(names):
        values = np.array([float(joints[n].get("velocity")) for n in names])
        if not np.all(np.isfinite(values) & (values > 0.)):
            raise ValueError("invalid URDF joint velocity")
        return values
    waist = rates([f"waist_{a}_joint" for a in ("yaw","roll","pitch")])
    arms = np.stack([rates([f"{n}_{s}_joint" for n in ARM_NAMES]) for s in "lr"])
    return waist, arms
