"""Pinned LIBERO predicate semantics over named world queries."""

import numpy as np


class GoalPredicates:
    """LIBERO object and site predicate rules for the pinned BDDL assets."""

    def __init__(self, world, metadata):
        self.world = world
        self.objects = metadata["objects"]
        self.sites = metadata["sites"]
        self.goals = metadata["goals"]

    def position(self, name):
        return self.world.body_position(self.objects[name]["body"])

    def contact(self, left, right):
        return self.world.has_contact(self.objects[left]["contact_geoms"],
                                      self.objects[right]["contact_geoms"])

    def joint_values(self, names):
        return (self.world.joint_position(name).item() for name in names)

    def stove_on(self, name):
        obj = self.objects[name]
        threshold = min(obj["articulation"]["default_turnon_ranges"])
        return any(value >= threshold for value in self.joint_values(obj["joints"]))

    def evaluate(self, goal):
        predicate, first, *args = goal
        predicate = predicate.lower()
        if predicate in ("open", "close"):
            site = self.sites.get(first)
            obj = self.objects[site["parent"] if site else first]
            joint_names = site["joints"] if site else obj["joints"]
            limits = obj["articulation"][f"default_{predicate}_ranges"]
            family = obj.get("object_type", "WoodenCabinet")
            positions = self.joint_values(joint_names)
            if family in ("ShortCabinet", "ShortFridge"):
                if predicate == "open":
                    return any(q > min(limits) for q in positions)
                return all(q < max(limits) for q in positions)
            if family not in ("WoodenCabinet", "WhiteCabinet", "Microwave"):
                raise ValueError(f"Unsupported articulated object {family}")
            if predicate == "open":
                return any(q < max(limits) for q in positions)
            return all(q > min(limits) for q in positions)
        if predicate == "turnon":
            return self.stove_on(first)
        if predicate == "turnoff":
            obj = self.objects[first]
            limit = max(obj["articulation"]["default_turnoff_ranges"])
            return all(q < limit for q in self.joint_values(obj["joints"]))
        second, = args
        point = self.position(first)
        if second not in self.sites:
            if predicate != "on":
                raise ValueError(f"Unsupported object predicate {goal}")
            support = self.position(second)
            return bool(support[2] <= point[2] and self.contact(second, first)
                        and np.linalg.norm(point[:2] - support[:2]) < 0.03)
        site = self.sites[second]
        position, rotation = self.world.site_pose(second)
        size = np.asarray(site["size"])
        if predicate == "in":
            extent = np.abs(rotation @ size)
            lower = position - extent
            lower[2] -= 0.01
            upper = position + extent
            return bool(np.all(point > lower) and np.all(point < upper))
        if predicate != "on":
            raise ValueError(f"Unsupported site predicate {goal}")
        if not site["under"]:
            return True
        delta = rotation @ (point - position)
        supported = size[2] - 0.005 < delta[2] < size[2] + 0.10
        inside = np.all(np.abs(delta[:2]) < size[:2])
        parent = site["parent"]
        return bool(supported and inside and (parent not in self.objects or self.contact(parent, first)))

    def update_visualization(self, names):
        for name in names:
            obj = self.objects[name]
            for site_name, default in obj["visual_sites"].values():
                active = self.stove_on(name) if "default_turnon_ranges" in obj["articulation"] else default
                self.world.set_site_visible(site_name, active)
