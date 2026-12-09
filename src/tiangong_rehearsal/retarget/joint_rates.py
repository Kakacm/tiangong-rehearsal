"""Joint speed limits in the Tiangong deployment URDF, in model joint order."""
import xml.etree.ElementTree as ET

import numpy as np

from .head import DEFAULT_NECK_URDF
from .. import paths
from .kinematics import ARM_NAMES, DIGITS, SIDES


FINGER_URDF = paths.TIANGONG_REVO2 / "urdf/tiangong3_revo2_pro_silver.urdf"


def finger_speeds(path=FINGER_URDF):
    joints = {j.get("name"): j for j in ET.parse(path).getroot().findall("joint")}
    names = ["thumb_metacarpal", *(f"{name}_proximal" for name in DIGITS)]
    values = np.array([[float(joints[f"{side}_{name}_joint"].find("limit").get("velocity"))
                        for name in names] for side in SIDES])
    if not np.all(np.isfinite(values) & (values > 0.)):
        raise ValueError("Invalid Revo2 drive speed in deployment URDF")
    return values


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
