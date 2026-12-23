"""Kubric helpers shared by the scene renderers (run inside the Kubric Docker image)."""
import kubric as kb


def matte(color):
    return kb.PrincipledBSDFMaterial(color=color, roughness=1.0, specular=0.0, metallic=0.0)


def camera_only(asset, renderer):
    """Make an object visible to camera rays only: no shadow, reflection or indirect light."""
    o = asset.linked_objects[renderer]
    if hasattr(o, "visible_shadow"):  # Blender >= 3.0
        o.visible_shadow = o.visible_glossy = o.visible_diffuse = o.visible_transmission = False
        o.visible_volume_scatter = False
    else:  # Blender 2.9x
        v = o.cycles_visibility
        v.shadow = v.glossy = v.diffuse = v.transmission = v.scatter = False


def add_walls(scene, p, n, wall_z, wall_half_h, reveal=0):
    """The two identical walls A and B; with reveal > 0 both tip over toward the camera from frame `reveal`."""
    import geometry
    for name, cx in (("wallA", p["cA"]), ("wallB", p["cB"])):
        w = kb.Cube(name=name, scale=(p["occ_width"] / 2, geometry.OCC_HALF_DEPTH, wall_half_h),
                    position=(cx, 0, wall_z), static=reveal <= 0,
                    material=matte(kb.Color.from_hsv(p["occ_hue"], 0.5, 0.5)))
        scene += w
        if reveal > 0:
            for f, (pos, quat) in enumerate(geometry.wall_fall_pose(cx, reveal, n, wall_z, wall_half_h), start=1):
                w.position, w.quaternion = pos, quat
                w.keyframe_insert("position", f)
                w.keyframe_insert("quaternion", f)

