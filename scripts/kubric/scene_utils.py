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
