"""Interactive environments. Each builder adds physically meaningful bodies (mass, friction, collision)."""
from __future__ import annotations
import mujoco
import numpy as np

G = mujoco.mjtGeom


def _box_body(wb, name, pos, size, rgba, mass=None, free=False, friction=(1.0, 0.005, 0.0001)):
    b = wb.add_body(name=name, pos=pos)
    if free:
        b.add_freejoint(name=f"{name}_free")
    kw = dict(name=f"{name}_geom", type=G.mjGEOM_BOX, size=size, rgba=rgba, friction=list(friction))
    if mass is not None:
        kw["mass"] = mass
    b.add_geom(**kw)
    return b


def _bottle(wb, name, pos, rgba=(0.2, 0.5, 0.9, 1)):
    """Water bottle: 0.6 L, radius 0.032 m, height 0.2 m, mass 0.55 kg (filled)."""
    b = wb.add_body(name=name, pos=pos)
    b.add_freejoint(name=f"{name}_free")
    b.add_geom(name=f"{name}_body", type=G.mjGEOM_CYLINDER, size=[0.032, 0.085, 0], rgba=list(rgba), mass=0.5,
               friction=[1.2, 0.01, 0.001], condim=4, solref=[0.01, 1], solimp=[0.9, 0.95, 0.001, 0.5, 2])
    b.add_geom(name=f"{name}_cap", type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.1], size=[0.014, 0.015, 0],
               rgba=[0.9, 0.9, 0.95, 1], mass=0.01, friction=[1.2, 0.01, 0.001])
    return b


def _cup(wb, name, pos, rgba=(0.9, 0.3, 0.3, 1)):
    b = wb.add_body(name=name, pos=pos)
    b.add_freejoint(name=f"{name}_free")
    b.add_geom(name=f"{name}_body", type=G.mjGEOM_CYLINDER, size=[0.04, 0.045, 0], rgba=list(rgba), mass=0.2,
               friction=[1.2, 0.01, 0.001], condim=4)
    return b


def kitchen(spec: mujoco.MjSpec) -> None:
    """Environment 1: kitchen with counter, table, bottle, cup, plate, drawer unit."""
    wb = spec.worldbody
    # kitchen counter (static) - the bottle starts here
    _box_body(wb, "counter", [0.52, 0.0, 0.35], [0.27, 0.55, 0.35], [0.75, 0.72, 0.65, 1])
    # delivery table to the side (user's table)
    _box_body(wb, "table", [0.30, -0.95, 0.35], [0.30, 0.30, 0.35], [0.55, 0.40, 0.28, 1])
    # plate on table
    b = wb.add_body(name="plate", pos=[0.40, -0.30, 0.705])
    b.add_freejoint(name="plate_free")
    b.add_geom(name="plate_geom", type=G.mjGEOM_CYLINDER, size=[0.09, 0.005, 0], rgba=[0.95, 0.95, 0.95, 1],
               mass=0.3, friction=[1.0, 0.005, 0.0001])
    _bottle(wb, "bottle", [0.40, -0.12, 0.785])
    _cup(wb, "cup", [0.42, 0.18, 0.745])
    # distractor objects
    _box_body(wb, "box_red", [0.55, 0.38, 0.73], [0.04, 0.04, 0.03], [0.85, 0.15, 0.15, 1], mass=0.2, free=True)
    _box_body(wb, "box_green", [0.55, -0.38, 0.73], [0.04, 0.04, 0.03], [0.15, 0.7, 0.2, 1], mass=0.2, free=True)





def _static(wb, name, pos, half, rgba):
    return _box_body(wb, name, pos, half, rgba)


def _drawer(wb, spec_unit_pos, name="drawer"):
    """Cabinet carcass (static) with a sliding drawer (slide joint, damped, travel 0.25 m)."""
    x, y, z = spec_unit_pos
    _box_body(wb, f"{name}_cabinet", [x, y, z], [0.22, 0.30, 0.30], [0.55, 0.45, 0.35, 1])
    d = wb.add_body(name=name, pos=[x - 0.225, y, z + 0.0])
    j = d.add_joint(name=f"{name}_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0, 0.25], damping=8.0, frictionloss=1.0)
    d.add_geom(name=f"{name}_front", type=G.mjGEOM_BOX, pos=[0, 0, 0], size=[0.012, 0.27, 0.12], rgba=[0.7, 0.6, 0.45, 1], mass=0.5)
    d.add_geom(name=f"{name}_handle", type=G.mjGEOM_CAPSULE, fromto=[-0.03, -0.08, 0.03, -0.03, 0.08, 0.03], size=[0.01, 0, 0], rgba=[0.2, 0.2, 0.2, 1], mass=0.1)
    d.add_geom(name=f"{name}_floor", type=G.mjGEOM_BOX, pos=[0.19, 0, -0.1], size=[0.19, 0.25, 0.01], rgba=[0.6, 0.5, 0.4, 1], mass=0.3)
    d.add_geom(name=f"{name}_wall_l", type=G.mjGEOM_BOX, pos=[0.19, 0.25, -0.04], size=[0.19, 0.01, 0.06], rgba=[0.6, 0.5, 0.4, 1], mass=0.1)
    d.add_geom(name=f"{name}_wall_r", type=G.mjGEOM_BOX, pos=[0.19, -0.25, -0.04], size=[0.19, 0.01, 0.06], rgba=[0.6, 0.5, 0.4, 1], mass=0.1)


def living_room(spec):
    wb = spec.worldbody
    _static(wb, "sofa", [-1.6, 1.8, 0.25], [0.45, 1.0, 0.25], [0.3, 0.35, 0.5, 1])
    _static(wb, "sofa_back", [-2.0, 1.8, 0.6], [0.08, 1.0, 0.25], [0.3, 0.35, 0.5, 1])
    _static(wb, "coffee_table", [0.2, 1.8, 0.2], [0.35, 0.5, 0.2], [0.5, 0.35, 0.25, 1])
    _static(wb, "tv_stand", [2.2, 1.8, 0.25], [0.25, 0.7, 0.25], [0.2, 0.2, 0.22, 1])
    _static(wb, "tv", [2.2, 1.8, 0.75], [0.03, 0.55, 0.3], [0.02, 0.02, 0.03, 1])
    _bottle(wb, "bottle", [0.20, 1.7, 0.485]); _cup(wb, "cup", [0.30, 2.0, 0.445])
    _box_body(wb, "book", [0.05, 1.9, 0.42], [0.10, 0.07, 0.015], [0.6, 0.2, 0.2, 1], mass=0.4, free=True)
    _box_body(wb, "storage_box", [0.2, 1.4, 0.45], [0.10, 0.10, 0.05], [0.8, 0.8, 0.6, 1], mass=0.6, free=True)


def warehouse(spec):
    wb = spec.worldbody
    for i, y in enumerate((-1.5, 1.5)):
        _static(wb, f"rack_{i}", [1.2, y, 0.8], [0.3, 0.9, 0.8], [0.25, 0.3, 0.4, 1])
    _static(wb, "station_a", [0.5, 0.0, 0.35], [0.3, 0.5, 0.35], [0.5, 0.5, 0.5, 1])
    _static(wb, "station_b", [0.5, -1.2, 0.35], [0.3, 0.4, 0.35], [0.5, 0.5, 0.5, 1])
    for i, (x, y, c) in enumerate([(0.5, 0.15, [0.7, 0.5, 0.3, 1]), (0.5, -0.1, [0.6, 0.45, 0.25, 1]), (0.45, 0.35, [0.8, 0.6, 0.35, 1])]):
        _box_body(wb, f"package_{i}", [x, y, 0.70 + 0.06], [0.08, 0.08, 0.06], c, mass=0.6, free=True)
    _static(wb, "pallet", [-1.0, 0.0, 0.07], [0.5, 0.5, 0.07], [0.55, 0.4, 0.2, 1])
    _static(wb, "pillar", [0.0, 0.9, 1.0], [0.08, 0.08, 1.0], [0.4, 0.4, 0.4, 1])


def automotive(spec):
    wb = spec.worldbody
    _static(wb, "assembly_station", [0.5, 0.0, 0.35], [0.35, 0.6, 0.35], [0.35, 0.4, 0.45, 1])
    _static(wb, "conveyor", [0.5, -1.4, 0.3], [0.25, 1.0, 0.3], [0.15, 0.15, 0.17, 1])
    _static(wb, "inspection_station", [-1.4, 0.0, 0.35], [0.3, 0.4, 0.35], [0.3, 0.45, 0.3, 1])
    _static(wb, "storage_rack", [0.5, 1.8, 0.6], [0.25, 0.6, 0.6], [0.4, 0.4, 0.45, 1])
    _static(wb, "chassis_frame", [0.5, 0.0, 0.76], [0.3, 0.5, 0.01], [0.2, 0.2, 0.25, 1])
    _box_body(wb, "brake_disc", [0.40, 0.15, 0.775], [0.07, 0.07, 0.015], [0.7, 0.7, 0.75, 1], mass=0.8, free=True)
    wb2 = wb.add_body(name="wheel_hub", pos=[0.45, -0.15, 0.78]); wb2.add_freejoint(name="wheel_hub_free")
    wb2.add_geom(name="wheel_hub_geom", type=G.mjGEOM_CYLINDER, size=[0.07, 0.02, 0], rgba=[0.5, 0.5, 0.55, 1], mass=0.9, friction=[1.0, 0.01, 0.001])
    _bottle(wb, "bottle", [0.30, 0.3, 0.855], rgba=(0.9, 0.6, 0.1, 1))


def lab(spec):
    wb = spec.worldbody
    _static(wb, "bench", [0.5, 0.0, 0.35], [0.3, 0.7, 0.35], [0.8, 0.8, 0.82, 1])
    _static(wb, "fixture", [0.45, 0.2, 0.72], [0.07, 0.07, 0.02], [0.2, 0.2, 0.25, 1])
    p = wb.add_body(name="peg", pos=[0.40, -0.2, 0.765]); p.add_freejoint(name="peg_free")
    p.add_geom(name="peg_geom", type=G.mjGEOM_CYLINDER, size=[0.015, 0.04, 0], rgba=[0.9, 0.3, 0.3, 1], mass=0.1, friction=[1.0, 0.01, 0.001])
    _bottle(wb, "bottle", [0.40, -0.12, 0.785]); _cup(wb, "cup", [0.42, 0.40, 0.745])
    _static(wb, "sensor_rig", [0.8, 0.0, 1.0], [0.04, 0.5, 0.04], [0.3, 0.3, 0.35, 1])


def kitchen_full(spec):
    kitchen(spec)
    _drawer(spec.worldbody, (0.9, -0.95, 0.30))


ENVIRONMENTS = {"kitchen": kitchen_full, "living_room": living_room, "warehouse": warehouse, "automotive": automotive, "lab": lab}


def kitchen_mission(spec):
    """Kitchen plus a floor obstacle between the robot start and the counter, for navigation/replanning tests."""
    kitchen_full(spec)
    _static(spec.worldbody, "crate", [-0.75, 0.0, 0.15], [0.15, 0.15, 0.15], [0.6, 0.35, 0.2, 1])


ENVIRONMENTS["kitchen_mission"] = kitchen_mission


def kitchen_task(spec):
    """Multi-object delivery: the crate stands off the direct line, and there are two red cubes and a green one."""
    kitchen_mission(spec)
    spec.body("crate").pos = [-0.75, 0.85, 0.15]
    spec.body("table").pos = [0.25, -1.45, 0.35]      # far enough to take two or three steps to it
    wb = spec.worldbody
    spec.geom("cup_body").rgba = [0.85, 0.85, 0.8, 1]; spec.body("cup").pos = [0.60, 0.48, 0.745]     # not a "red object" here
    spec.body("box_red").pos = [0.38, 0.08, 0.73]; spec.body("box_green").pos = [0.38, -0.40, 0.73]
    spec.geom("box_red_geom").size = spec.geom("box_green_geom").size = [0.03, 0.03, 0.03]
    _box_body(wb, "box_red2", [0.38, 0.34, 0.73], [0.03, 0.03, 0.03], [0.85, 0.15, 0.15, 1], mass=0.2, free=True)
    for n in ("box_red_geom", "box_green_geom", "box_red2_geom"):
        spec.geom(n).friction = [1.4, 0.02, 0.001]; spec.geom(n).condim = 4


ENVIRONMENTS["kitchen_task"] = kitchen_task


def kitchen_mission_far(spec):
    """The mission scene with the second table moved out so there is a real walk between the two tables (crate stays in the way)."""
    kitchen_mission(spec)
    spec.body("table").pos = [0.25, -1.45, 0.35]
    spec.body("crate").pos = [-0.75, 0.5, 0.15]          # off the straight line: a gentle swerve, not a hairpin the learned gait cannot follow


ENVIRONMENTS["kitchen_mission_far"] = kitchen_mission_far


def kitchen_task2(spec):
    """Two-object carries between two tables. Five objects on the counter at five slots (y = -0.4 ... 0.4, 0.2 m apart): the blue bottle,
    two red cubes, a green cube and the white plate. The plate stands on its edge in a two-rail rack (a flat plate cannot be pinched)."""
    kitchen_mission(spec)
    wb = spec.worldbody
    spec.body("crate").pos = [-0.75, 0.85, 0.15]
    spec.body("table").pos = [0.25, -1.70, 0.35]; spec.geom("table_geom").size = [0.45, 0.30, 0.35]      # wide enough to set down two things side by side
    spec.geom("cup_body").rgba = [0.85, 0.85, 0.8, 1]; spec.body("cup").pos = [0.60, 0.50, 0.745]
    spec.body("bottle").pos = [0.40, 0.0, 0.785]
    spec.body("box_red").pos = [0.40, 0.20, 0.73]; spec.body("box_green").pos = [0.40, -0.40, 0.73]
    spec.geom("box_red_geom").size = spec.geom("box_green_geom").size = [0.03, 0.03, 0.03]
    _box_body(wb, "box_red2", [0.40, -0.20, 0.73], [0.03, 0.03, 0.03], [0.85, 0.15, 0.15, 1], mass=0.2, free=True)
    for n in ("box_red_geom", "box_green_geom", "box_red2_geom"):
        spec.geom(n).friction = [1.4, 0.02, 0.001]; spec.geom(n).condim = 4
    spec.body("plate").pos = [0.34, 0.40, 0.705 + 0.09]; spec.body("plate").quat = [0.7071068, 0, 0.7071068, 0]       # axis along x
    spec.geom("plate_geom").size = [0.09, 0.005, 0]; spec.geom("plate_geom").friction = [1.8, 0.02, 0.02]; spec.geom("plate_geom").condim = 6      # rolling resistance: a plate set down on its rim must not roll away on a push      # a glazed plate would slip in these soft fingertips
    for k, dx in enumerate((-0.016, 0.016)):        # a 2.4 cm slot for a 1 cm plate: a plate yawed by the pinch must not jam in the rails
        _box_body(wb, f"rack{k}", [0.34 + dx, 0.40, 0.715], [0.004, 0.015, 0.015], [0.5, 0.5, 0.5, 1])


ENVIRONMENTS["kitchen_task2"] = kitchen_task2


def add_plate_locator(spec, rel_xy):
    """A locator for the plate on table 2: a square tray (24 cm inside, 3 cm walls) fixed to the table. The robot lowers the plate on its rim into it; it settles flat inside and the walls keep it, and anything the hand drags on the way out, on the table. rel_xy is the tray centre relative to the table centre."""
    tb = spec.body("table"); top = 0.35; x, y = rel_xy; ih, wt, wh = 0.12, 0.005, 0.015      # inner half width, wall half thickness, wall half height
    for k, (dx, dy, sx, sy) in enumerate(((ih + wt, 0, wt, ih + 2 * wt), (-ih - wt, 0, wt, ih + 2 * wt), (0, ih + wt, ih + 2 * wt, wt), (0, -ih - wt, ih + 2 * wt, wt))):
        tb.add_geom(name=f"loc_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, wh], pos=[x + dx, y + dy, top + wh], rgba=[0.35, 0.35, 0.38, 1])


def add_bottle_locator(spec, rel_xy, ih=0.06, wh=0.05):
    """A holder for the bottle on table 2: four low walls around the spot (inner half width ih, wall height 2*wh), so a bottle set down a little off-centre or leaning cannot fall over the edge or topple flat."""
    tb = spec.body("table"); top = 0.35; x, y = rel_xy; wt = 0.004
    for k, (dx, dy, sx, sy) in enumerate(((ih + wt, 0, wt, ih + 2 * wt), (-ih - wt, 0, wt, ih + 2 * wt), (0, ih + wt, ih + 2 * wt, wt), (0, -ih - wt, ih + 2 * wt, wt))):
        tb.add_geom(name=f"bloc_wall{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[sx, sy, wh], pos=[x + dx, y + dy, top + wh], rgba=[0.35, 0.35, 0.38, 1])
