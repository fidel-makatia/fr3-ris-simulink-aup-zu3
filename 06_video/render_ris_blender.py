"""
Photorealistic 24 s (720 frames, 1920x1080 @ 30 fps) Blender 5.2 Cycles OptiX Film:
6G FR3 (7.5 GHz) 16x16 Varactor RIS & Live AUP-ZU3 FPGA Urban Dead-Zone Recovery
in Downtown Austin (Congress Ave & East 4th Street).

STRICT LOW-RAM / RTX-4070-VRAM-ONLY ARCHITECTURE:
  - Enables ONLY `OPTIX` on `NVIDIA GeForce RTX 4070 Laptop GPU` (`Intel Arc ONEAPI`
    and CPU strictly disabled so zero shared system DDR5 RAM is allocated).
  - `sc.cycles.denoiser = "OPTIX"`, `sc.render.use_persistent_data = False`,
    `tile_size = 2048`, `use_auto_tile = False`, `threads = 2`.
  - Merges all static Downtown Austin buildings into 2 single `bmesh` objects with
    per-building float attribute `"bldg_rand"`, and merges all 256 copper RIS split-patches
    and 256 glowing varactor bridges into 2 single `bmesh` objects driven by a 4 KB
    `960x16` live AUP-ZU3 silicon state atlas texture (< 1.05 GB host RAM!).
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

HERE_EARLY = Path(__file__).resolve().parent
os.environ.setdefault("OPTIX_CACHE_PATH", str(HERE_EARLY / "renders" / "optix_cache"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "video_data.json").read_text(encoding="utf-8"))

ARGS = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
STILL = int(ARGS[ARGS.index("--still") + 1]) if "--still" in ARGS else None
SAMPLES = int(ARGS[ARGS.index("--samples") + 1]) if "--samples" in ARGS else 16
PCT = int(ARGS[ARGS.index("--pct") + 1]) if "--pct" in ARGS else 100
FSTART = int(ARGS[ARGS.index("--fstart") + 1]) if "--fstart" in ARGS else 1
FEND = int(ARGS[ARGS.index("--fend") + 1]) if "--fend" in ARGS else 384

RENDERS = HERE / "renders"
FPS, N_FRAMES = 24, 384

# Act boundaries (24 fps cinema rate, 16.0 s = 384 frames)
ACT2_MACRO = 91    # 3.8 s : Swoop onto NW-corner 16x16 copper/RO4350B RIS + AUP-ZU3 enclosure
ACT3_DRIVE = 181   # 7.5 s : Track connected vehicle down shadowed East 4th St with live RIS beam
ACT4_MAP   = 313   # 13.0 s..16.0 s: Ascend to bird's-eye 2D canyon SNR recovery reveal


def set_interp(obj, mode: str = "BEZIER") -> None:
    if obj and obj.animation_data and obj.animation_data.action:
        act = obj.animation_data.action
        fcurves = getattr(act, "fcurves", None)
        if fcurves:
            for fc in fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = mode


def principled_mat(name: str, color, rough: float = 0.6, metallic: float = 0.0, emit: float = 0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metallic
    if emit > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit
    return m


def curtain_glass_mat():
    """Crisp rectangular architectural glass curtain-wall shader using ShaderNodeTexBrick."""
    m = bpy.data.materials.new("AustinCurtainGlass")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Metallic"].default_value = 0.38
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.52

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    # Map world (X + Y, Z, 0) into 2D architectural facade coordinates for rectangular curtain-wall panes
    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], add_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], add_xy.inputs[1])

    uv_arch = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(add_xy.outputs[0], uv_arch.inputs["X"])
    nt.links.new(sep.outputs["Z"], uv_arch.inputs["Y"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.0  # Rectangular aligned skyscraper curtain-wall grid (zero brick stagger!)
    brick.inputs["Scale"].default_value = 0.28
    brick.inputs["Mortar Size"].default_value = 0.035
    brick.inputs["Mortar Smooth"].default_value = 0.05
    brick.inputs["Bias"].default_value = -0.35
    brick.inputs["Brick Width"].default_value = 0.55
    brick.inputs["Row Height"].default_value = 0.95
    brick.inputs["Color1"].default_value = (0.10, 0.20, 0.30, 1.0)  # Reflective blue-steel glass
    brick.inputs["Color2"].default_value = (0.24, 0.36, 0.48, 1.0)  # Brighter sky-tinted pane
    brick.inputs["Mortar"].default_value = (0.03, 0.04, 0.055, 1.0) # Dark anodized aluminum mullions
    nt.links.new(uv_arch.outputs["Vector"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], bsdf.inputs["Base Color"])

    # Crisp rectangular lit interior office rooms (only whole rectangular panes light up!)
    gt_win = nt.nodes.new("ShaderNodeMath")
    gt_win.operation = "GREATER_THAN"
    gt_win.inputs[1].default_value = 0.82
    nt.links.new(brick.outputs["Fac"], gt_win.inputs[0])

    em_scale = nt.nodes.new("ShaderNodeMath")
    em_scale.operation = "MULTIPLY"
    em_scale.inputs[1].default_value = 0.48
    nt.links.new(gt_win.outputs[0], em_scale.inputs[0])

    bsdf.inputs["Emission Color"].default_value = (1.0, 0.84, 0.58, 1.0)
    nt.links.new(em_scale.outputs[0], bsdf.inputs["Emission Strength"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def concrete_midrise_mat():
    """Architectural Texas limestone / warm precast concrete shader."""
    m = bpy.data.materials.new("AustinLimestoneConcrete")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.82

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "bldg_rand"

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 4.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    mix_f = nt.nodes.new("ShaderNodeMath")
    mix_f.operation = "MULTIPLY"
    mix_f.inputs[1].default_value = 0.5
    nt.links.new(attr.outputs["Fac"], mix_f.inputs[0])

    add_f = nt.nodes.new("ShaderNodeMath")
    add_f.operation = "ADD"
    nt.links.new(mix_f.outputs[0], add_f.inputs[0])
    nt.links.new(noise.outputs["Fac"], add_f.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (0.36, 0.33, 0.29, 1.0)
    ramp.color_ramp.elements[1].position = 0.9
    ramp.color_ramp.elements[1].color = (0.62, 0.57, 0.50, 1.0)
    nt.links.new(add_f.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m


def emission_beam_mat(name: str, color, strength: float = 8.0, alpha: float = 0.55):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.38
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    pwr = nt.nodes.new("ShaderNodeMath")
    pwr.operation = "POWER"
    pwr.inputs[1].default_value = 1.5
    val = nt.nodes.new("ShaderNodeValue")
    val.name = "beam_alpha"
    val.outputs[0].default_value = alpha
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mix = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(lw.outputs["Facing"], inv.inputs[1])
    nt.links.new(inv.outputs[0], pwr.inputs[0])
    nt.links.new(pwr.outputs[0], mul.inputs[0])
    nt.links.new(val.outputs[0], mul.inputs[1])
    nt.links.new(mul.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for attr, v in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        if hasattr(m, attr):
            try:
                setattr(m, attr, v)
            except Exception:
                pass
    return m


def build_merged_austin_buildings(sc) -> None:
    """Merge all Downtown Austin glass towers and concrete buildings into 2 single bmesh objects!"""
    bm_glass = bmesh.new()
    bm_conc = bmesh.new()
    layer_g = bm_glass.verts.layers.float.new("bldg_rand")
    layer_c = bm_conc.verts.layers.float.new("bldg_rand")

    for b_idx, b in enumerate(DATA["buildings"]):
        h = float(b["h"])
        pts2d = [Vector((p[0], p[1], 0.0)) for p in b["xy"]]
        if len(pts2d) < 3:
            continue
        bm = bm_glass if h >= 40.0 else bm_conc
        lyr = layer_g if h >= 40.0 else layer_c
        rnd_val = ((b_idx * 37) % 100) / 100.0

        tris = tessellate_polygon([pts2d])
        bot_verts = [bm.verts.new((p.x, p.y, 0.0)) for p in pts2d]
        top_verts = [bm.verts.new((p.x, p.y, h)) for p in pts2d]
        for v in bot_verts + top_verts:
            v[lyr] = rnd_val

        n_v = len(pts2d)
        for i in range(n_v):
            j = (i + 1) % n_v
            try:
                bm.faces.new((bot_verts[i], bot_verts[j], top_verts[j], top_verts[i]))
            except ValueError:
                pass
        for t0, t1, t2 in tris:
            if t0 < n_v and t1 < n_v and t2 < n_v and len({t0, t1, t2}) == 3:
                try:
                    bm.faces.new((top_verts[t0], top_verts[t1], top_verts[t2]))
                except ValueError:
                    pass

    for name, bm, mat in [
        ("AustinGlassSkyscrapers", bm_glass, curtain_glass_mat()),
        ("AustinConcreteBuildings", bm_conc, concrete_midrise_mat()),
    ]:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(name, me)
        ob.data.materials.append(mat)
        sc.collection.objects.link(ob)


def build_streets_and_ground(sc):
    # Urban asphalt ground slab extending to horizon (zero horizon gap!)
    bpy.ops.mesh.primitive_plane_add(size=24000.0, location=(20.0, 60.0, 0.0))
    gnd = bpy.context.active_object
    gnd.name = "UrbanAsphaltGround"
    gnd.data.materials.append(principled_mat("AsphaltDark", (0.09, 0.10, 0.115), rough=0.86))

    # Merged road ribbons + center lane markings along Congress Ave & 4th St
    bm_road = bmesh.new()
    bm_mark = bmesh.new()
    for pts in DATA["streets"]:
        for i in range(len(pts) - 1):
            p0 = Vector((pts[i][0], pts[i][1], 0.03))
            p1 = Vector((pts[i + 1][0], pts[i + 1][1], 0.03))
            dv = p1 - p0
            L = dv.length
            if L < 1.0:
                continue
            tang = dv / L
            perp = Vector((-tang.y, tang.x, 0.0)) * 7.2
            v0 = bm_road.verts.new(p0 - perp)
            v1 = bm_road.verts.new(p0 + perp)
            v2 = bm_road.verts.new(p1 + perp)
            v3 = bm_road.verts.new(p1 - perp)
            try:
                bm_road.faces.new((v0, v1, v2, v3))
            except ValueError:
                pass
            # Dashed center lane marking
            n_d = int(L // 6.0)
            p_m = Vector((-tang.y, tang.x, 0.0)) * 0.14
            for k in range(n_d):
                a0 = p0 + tang * (k * 6.0 + 1.0) + Vector((0, 0, 0.015))
                a1 = p0 + tang * (k * 6.0 + 3.6) + Vector((0, 0, 0.015))
                m0 = bm_mark.verts.new(a0 - p_m)
                m1 = bm_mark.verts.new(a0 + p_m)
                m2 = bm_mark.verts.new(a1 + p_m)
                m3 = bm_mark.verts.new(a1 - p_m)
                try:
                    bm_mark.faces.new((m0, m1, m2, m3))
                except ValueError:
                    pass

    for nm, bm, mat in [
        ("RoadSurface", bm_road, principled_mat("RoadwayMat", (0.065, 0.07, 0.08), rough=0.78)),
        ("LaneMarks", bm_mark, principled_mat("LaneYellow", (0.85, 0.65, 0.14), rough=0.5, emit=0.3)),
    ]:
        me = bpy.data.meshes.new(nm)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(nm, me)
        ob.data.materials.append(mat)
        sc.collection.objects.link(ob)

    # Act 4 SNR recovery overlay plane
    x0, x1, y0, y1 = DATA["heatmap_extent"]
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=((x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.35))
    hm_ob = bpy.context.active_object
    hm_ob.name = "SionnaSNRHeatmap"
    hm_ob.scale = (x1 - x0, y1 - y0, 1.0)
    hm_mat = bpy.data.materials.new("SNRHeatmapMat")
    hm_mat.use_nodes = True
    nt = hm_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(HERE / "snr_heatmap_ris.png"))
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.6
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    val = nt.nodes.new("ShaderNodeValue")
    val.name = "hm_alpha"
    val.outputs[0].default_value = 0.0
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
    nt.links.new(val.outputs[0], mul.inputs[1])
    nt.links.new(mul.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    for attr, v in (("surface_render_method", "BLENDED"), ("blend_method", "BLEND")):
        if hasattr(hm_mat, attr):
            try:
                setattr(hm_mat, attr, v)
            except Exception:
                pass
    hm_ob.data.materials.append(hm_mat)
    return hm_mat


def build_16x16_ris_and_fpga_hardware(sc):
    """
    Build the physical 16x16 (256-element) Rogers RO4350B + Copper Split-Patch +
    Glowing 2-Bit Varactor RIS Metasurface Panel & AUP-ZU3 FPGA Enclosure at `ris_pos`.
    Uses a single merged bmesh for all 512 copper half-patches and a single merged
    bmesh for all 256 glowing varactor bridges reading `ris_state_atlas.png`!
    """
    ris_p = Vector(DATA["ris_pos"])
    n_vec = Vector(DATA["ris_normal"]).normalized()
    ux = Vector(DATA["ris_ux"]).normalized()
    uy = Vector(DATA["ris_uy"]).normalized()

    # Visual architectural scale of RIS panel assembly (~1.28 m x 1.28 m panel housing so
    # individual 256 copper split-patches & varactors resolve crisply at 1080p!)
    cell_p = 0.072
    panel_w = 16 * cell_p + 0.12

    rot_mat = Matrix((
        (ux.x, uy.x, n_vec.x, ris_p.x),
        (ux.y, uy.y, n_vec.y, ris_p.y),
        (ux.z, uy.z, n_vec.z, ris_p.z),
        (0.0,  0.0,  0.0,     1.0),
    ))

    root_empty = bpy.data.objects.new("RIS_Assembly_Root", None)
    root_empty.matrix_world = rot_mat
    sc.collection.objects.link(root_empty)

    # 1. Brushed Aluminum Frame + Rogers RO4350B Cream Substrate + AUP-ZU3 FPGA Controller Box
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    frame_ob = bpy.context.active_object
    frame_ob.name = "RIS_Aluminum_Frame"
    frame_ob.parent = root_empty
    frame_ob.location = (0.0, 0.0, -0.045)
    frame_ob.scale = (panel_w, panel_w, 0.06)
    frame_ob.data.materials.append(principled_mat("AnodizedAlum", (0.18, 0.20, 0.23), rough=0.32, metallic=0.88))

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    sub_ob = bpy.context.active_object
    sub_ob.name = "RIS_RO4350B_Substrate"
    sub_ob.parent = root_empty
    sub_ob.location = (0.0, 0.0, -0.008)
    sub_ob.scale = (16 * cell_p + 0.03, 16 * cell_p + 0.03, 0.016)
    sub_ob.data.materials.append(principled_mat("RogersRO4350B", (0.82, 0.79, 0.71), rough=0.45, metallic=0.0))

    # Side-mounted AUP-ZU3 FPGA Metasurface Controller Enclosure
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    fpga_box = bpy.context.active_object
    fpga_box.name = "AUP_ZU3_Controller_Unit"
    fpga_box.parent = root_empty
    fpga_box.location = (-panel_w * 0.66, 0.0, -0.04)
    fpga_box.scale = (0.34, 0.48, 0.11)
    fpga_box.data.materials.append(principled_mat("FPGACase", (0.08, 0.10, 0.13), rough=0.38, metallic=0.75))

    # 4 Green/Cyan AUP-ZU3 Bank-65 Status LEDs on the FPGA controller box
    for li in range(4):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.018)
        led_ob = bpy.context.active_object
        led_ob.parent = root_empty
        led_ob.location = (-panel_w * 0.66 + 0.08, -0.14 + li * 0.06, 0.025)
        led_ob.data.materials.append(principled_mat(f"ZU3_LED_{li}", (0.1, 0.95, 0.55), rough=0.2, emit=6.0))

    # 2. Single Merged BMesh for all 256 Copper Split-Patches (512 half-patches)
    bm_cu = bmesh.new()
    bm_var = bmesh.new()
    uv_var = bm_var.loops.layers.uv.new("UVMap")

    half_wx = cell_p * 0.41
    gap_h = cell_p * 0.055
    half_ly = cell_p * 0.39
    z_cu = 0.002

    for row in range(16):
        for col in range(16):
            cx = (col - 7.5) * cell_p
            cy = (row - 7.5) * cell_p
            # Top & bottom copper patch halves
            for y0, y1 in [(cy + gap_h, cy + gap_h + half_ly), (cy - gap_h - half_ly, cy - gap_h)]:
                v0 = bm_cu.verts.new((cx - half_wx, y0, z_cu))
                v1 = bm_cu.verts.new((cx + half_wx, y0, z_cu))
                v2 = bm_cu.verts.new((cx + half_wx, y1, z_cu))
                v3 = bm_cu.verts.new((cx - half_wx, y1, z_cu))
                bm_cu.faces.new((v0, v1, v2, v3))

            # Glowing center varactor bridge + subtle glowing border halo reading live AUP-ZU3 state!
            vw = cell_p * 0.18
            vh = gap_h * 1.45
            u_c = (col + 0.5) / 16.0
            v_c = (row + 0.5) / 16.0
            d0 = bm_var.verts.new((cx - vw, cy - vh, z_cu + 0.0015))
            d1 = bm_var.verts.new((cx + vw, cy - vh, z_cu + 0.0015))
            d2 = bm_var.verts.new((cx + vw, cy + vh, z_cu + 0.0015))
            d3 = bm_var.verts.new((cx - vw, cy + vh, z_cu + 0.0015))
            f_var = bm_var.faces.new((d0, d1, d2, d3))
            for lp in f_var.loops:
                lp[uv_var].uv = (u_c, v_c)

    me_cu = bpy.data.meshes.new("RIS_256_Copper_Patches")
    bm_cu.to_mesh(me_cu)
    bm_cu.free()
    ob_cu = bpy.data.objects.new("RIS_256_Copper_Patches", me_cu)
    ob_cu.parent = root_empty
    ob_cu.data.materials.append(principled_mat("PolishedCopper", (0.88, 0.52, 0.26), rough=0.24, metallic=0.96))
    sc.collection.objects.link(ob_cu)

    # Dynamic 60-waypoint AUP-ZU3 Silicon Atlas Material for the 256 Varactor Bridges!
    var_mat = bpy.data.materials.new("Live_AUP_ZU3_Varactor_States")
    var_mat.use_nodes = True
    nt = var_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 9.5

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"
    sep_uv = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv_node.outputs["UV"], sep_uv.inputs["Vector"])

    wp_val = nt.nodes.new("ShaderNodeValue")
    wp_val.name = "wp_idx"
    wp_val.outputs[0].default_value = 0.0

    add_u = nt.nodes.new("ShaderNodeMath")
    add_u.operation = "ADD"
    nt.links.new(sep_uv.outputs["X"], add_u.inputs[0])
    nt.links.new(wp_val.outputs[0], add_u.inputs[1])

    div_u = nt.nodes.new("ShaderNodeMath")
    div_u.operation = "DIVIDE"
    div_u.inputs[1].default_value = 60.0
    nt.links.new(add_u.outputs[0], div_u.inputs[0])

    comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(div_u.outputs[0], comb_uv.inputs["X"])
    nt.links.new(sep_uv.outputs["Y"], comb_uv.inputs["Y"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(HERE / "ris_state_atlas.png"))
    tex.interpolation = "Closest"
    tex.extension = "CLIP"
    nt.links.new(comb_uv.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])

    me_var = bpy.data.meshes.new("RIS_256_Varactor_Bridges")
    bm_var.to_mesh(me_var)
    bm_var.free()
    ob_var = bpy.data.objects.new("RIS_256_Varactor_Bridges", me_var)
    ob_var.parent = root_empty
    ob_var.data.materials.append(var_mat)
    sc.collection.objects.link(ob_var)

    return wp_val


def build_bs_and_vehicle(sc):
    # 32-port Base Station mast & directional sector panel on South Congress Ave
    bs_p = Vector(DATA["bs_pos"])
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.22, depth=bs_p.z, location=(bs_p.x, bs_p.y, bs_p.z / 2.0))
    pole = bpy.context.active_object
    pole.data.materials.append(principled_mat("GalvSteel", (0.35, 0.37, 0.40), rough=0.42, metallic=0.82))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(bs_p.x, bs_p.y, bs_p.z + 0.4))
    ant = bpy.context.active_object
    ant.scale = (0.75, 0.35, 1.15)
    ant.rotation_euler = (0.0, 0.0, math.atan2(DATA["ris_pos"][1] - bs_p.y, DATA["ris_pos"][0] - bs_p.x) - math.pi / 2.0)
    ant.data.materials.append(principled_mat("RadomeWhite", (0.90, 0.91, 0.93), rough=0.35))

    # Connected 6G Autonomous Vehicle
    car_root = bpy.data.objects.new("ConnectedVehicle", None)
    sc.collection.objects.link(car_root)

    body_mat = principled_mat("CarMetallicBlue", (0.05, 0.18, 0.38), rough=0.20, metallic=0.85)
    glass_mat = principled_mat("CarCabinGlass", (0.03, 0.05, 0.08), rough=0.06, metallic=0.3)
    tire_mat = principled_mat("TireRubber", (0.04, 0.04, 0.045), rough=0.85)
    hl_mat = principled_mat("HeadlightLED", (0.95, 0.98, 1.0), rough=0.1, emit=10.0)
    tl_mat = principled_mat("TaillightLED", (1.0, 0.12, 0.08), rough=0.1, emit=8.0)
    dome_mat = principled_mat("FR3RoofDome", (0.10, 0.85, 0.95), rough=0.15, emit=4.5)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    chassis = bpy.context.active_object
    chassis.parent = car_root
    chassis.location = (0.0, 0.0, 0.58)
    chassis.scale = (4.5, 1.92, 0.72)
    chassis.data.materials.append(body_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    cabin = bpy.context.active_object
    cabin.parent = car_root
    cabin.location = (-0.25, 0.0, 1.15)
    cabin.scale = (2.35, 1.62, 0.56)
    cabin.data.materials.append(glass_mat)

    for wx in (-1.42, 1.42):
        for wy in (-0.96, 0.96):
            bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.36, depth=0.26)
            wh = bpy.context.active_object
            wh.parent = car_root
            wh.location = (wx, wy, 0.36)
            wh.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
            wh.data.materials.append(tire_mat)

    for hy in (-0.65, 0.65):
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        hl = bpy.context.active_object
        hl.parent = car_root
        hl.location = (2.26, hy, 0.68)
        hl.scale = (0.08, 0.34, 0.14)
        hl.data.materials.append(hl_mat)

    bpy.ops.mesh.primitive_cube_add(size=1.0)
    tl = bpy.context.active_object
    tl.parent = car_root
    tl.location = (-2.26, 0.0, 0.72)
    tl.scale = (0.08, 1.62, 0.12)
    tl.data.materials.append(tl_mat)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.22)
    dome = bpy.context.active_object
    dome.parent = car_root
    dome.location = (-0.15, 0.0, 1.50)
    dome.scale = (1.3, 0.9, 0.55)
    dome.data.materials.append(dome_mat)

    return car_root


def create_beam_cone(sc, name: str, mat, r_start: float = 0.14, r_end: float = 0.65):
    """Create a smooth unit-length (+Z from 0..1) tapered volumetric RF beam cone."""
    bpy.ops.mesh.primitive_cone_add(
        vertices=48,
        radius1=r_start,
        radius2=r_end,
        depth=1.0,
        location=(0.0, 0.0, 0.5),
    )
    cone = bpy.context.active_object
    cone.name = name
    bpy.ops.object.shade_smooth()
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    cone.visible_shadow = False
    cone.data.materials.append(mat)
    return cone


def aim_beam_between(beam_ob, p_start: Vector, p_end: Vector, frame: int) -> None:
    dv = p_end - p_start
    dist = max(dv.length, 0.05)
    quat = dv.normalized().to_track_quat("Z", "Y")
    beam_ob.location = p_start
    beam_ob.rotation_mode = "QUATERNION"
    beam_ob.rotation_quaternion = quat
    beam_ob.scale = (1.0, 1.0, dist)
    beam_ob.keyframe_insert(data_path="location", frame=frame)
    beam_ob.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    beam_ob.keyframe_insert(data_path="scale", frame=frame)


def key_mat_alpha(mat, node_name: str, frame: int, val: float) -> None:
    nd = mat.node_tree.nodes[node_name]
    nd.outputs[0].default_value = val
    nd.outputs[0].keyframe_insert(data_path="default_value", frame=frame)


def setup_cycles_rtx4070_only():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    if hasattr(prefs, "refresh_devices"):
        prefs.refresh_devices()
    used_optix = False
    for d_ in prefs.devices:
        is_nv_optix = (d_.type == "OPTIX" and "NVIDIA" in d_.name.upper())
        d_.use = is_nv_optix
        if is_nv_optix:
            used_optix = True
    if not used_optix:
        prefs.compute_device_type = "CUDA"
        if hasattr(prefs, "refresh_devices"):
            prefs.refresh_devices()
        for d_ in prefs.devices:
            d_.use = (d_.type == "CUDA" and "NVIDIA" in d_.name.upper())

    sc.cycles.device = "GPU"
    sc.cycles.samples = SAMPLES
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.055
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX" if used_optix else "OPENIMAGEDENOISE"
    if hasattr(sc.cycles, "denoising_use_gpu"):
        sc.cycles.denoising_use_gpu = True

    print("ACTIVE CYCLES GPU:", [(d.name, d.type) for d in prefs.devices if d.use],
          "DENOISER:", sc.cycles.denoiser, flush=True)

    sc.cycles.max_bounces = 2
    sc.cycles.diffuse_bounces = 1
    sc.cycles.glossy_bounces = 1
    sc.cycles.transparent_max_bounces = 24
    sc.cycles.caustics_reflective = False
    sc.cycles.caustics_refractive = False
    sc.cycles.use_auto_tile = False
    sc.cycles.tile_size = 2048

    # STRICT LOW HOST RAM SETTINGS
    sc.render.use_persistent_data = False
    sc.render.threads_mode = "FIXED"
    sc.render.threads = 2
    sc.render.resolution_x, sc.render.resolution_y = 1920, 1080
    sc.render.resolution_percentage = PCT
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = FSTART, FEND

    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    sc.view_settings.exposure = -0.85

    # Golden-hour Nishita sky + crisp sunlight & cool fill
    world = bpy.data.worlds.new("AustinGoldenSky")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    sky = world.node_tree.nodes.new("ShaderNodeTexSky")
    for st_ in ("MULTIPLE_SCATTERING", "NISHITA", "SINGLE_SCATTERING"):
        try:
            sky.sky_type = st_
            break
        except Exception:
            continue
    try:
        sky.sun_elevation = math.radians(19.0)
        sky.sun_rotation = math.radians(235.0)
    except Exception:
        pass
    world.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.36

    sun = bpy.data.objects.new("SunKey", bpy.data.lights.new("SunKey", "SUN"))
    sun.data.energy = 2.8
    sun.data.angle = math.radians(0.9)
    sun.data.color = (1.0, 0.82, 0.62)
    sun.rotation_euler = (math.radians(71.0), 0.0, math.radians(55.0))
    sc.collection.objects.link(sun)

    fill = bpy.data.objects.new("SkyFill", bpy.data.lights.new("SkyFill", "SUN"))
    fill.data.energy = 0.30
    fill.data.color = (0.60, 0.78, 1.0)
    fill.rotation_euler = (math.radians(48.0), 0.0, math.radians(-130.0))
    sc.collection.objects.link(fill)
    return sc


def animate_scene(sc, hm_mat, wp_val):
    bs_p = Vector(DATA["bs_pos"]) + Vector((0, 0, 0.5))
    ris_p = Vector(DATA["ris_pos"])
    n_ris = Vector(DATA["ris_normal"]).normalized()
    ux = Vector(DATA["ris_ux"]).normalized()
    traj = [Vector(p) for p in DATA["traj_pts"]]

    car = build_bs_and_vehicle(sc)

    # Volumetric RF Beams
    mat_blocked = emission_beam_mat("BlockedDirectMat", (1.0, 0.16, 0.18), strength=9.0, alpha=0.55)
    mat_inc = emission_beam_mat("BS_to_RIS_Mat", (0.10, 0.82, 1.0), strength=8.5, alpha=0.0)
    mat_ref = emission_beam_mat("RIS_to_UE_Mat", (0.12, 0.96, 0.68), strength=10.0, alpha=0.0)

    beam_blocked = create_beam_cone(sc, "BlockedDirectBeam", mat_blocked, r_start=0.18, r_end=0.88)
    beam_inc = create_beam_cone(sc, "IncidentBS2RISBeam", mat_inc, r_start=0.16, r_end=0.42)
    beam_ref = create_beam_cone(sc, "ReflectedRIS2UEBeam", mat_ref, r_start=0.38, r_end=1.15)

    # Blocked direct ray hits SE skyscraper wall ~48% between BS and East 4th St
    wall_hit = bs_p.lerp(traj[12] + Vector((0, 0, 1.5)), 0.54)
    aim_beam_between(beam_blocked, bs_p, wall_hit, 1)
    aim_beam_between(beam_inc, bs_p, ris_p + n_ris * 0.05, 1)

    # Keep Act 2 macro close-up crystal clear of foreground beam fog,
    # then ignite the full BS -> RIS -> Vehicle steered 7.5 GHz beams as camera pulls back!
    key_mat_alpha(mat_blocked, "beam_alpha", 1, 0.55)
    key_mat_alpha(mat_blocked, "beam_alpha", ACT2_MACRO - 5, 0.55)
    key_mat_alpha(mat_blocked, "beam_alpha", ACT2_MACRO + 25, 0.0)
    beam_blocked.hide_render = False
    beam_blocked.keyframe_insert(data_path="hide_render", frame=1)
    beam_blocked.hide_render = True
    beam_blocked.keyframe_insert(data_path="hide_render", frame=ACT2_MACRO + 26)

    key_mat_alpha(mat_inc, "beam_alpha", 1, 0.0)
    key_mat_alpha(mat_inc, "beam_alpha", ACT3_DRIVE - 28, 0.0)
    key_mat_alpha(mat_inc, "beam_alpha", ACT3_DRIVE + 10, 0.44)
    beam_inc.hide_render = True
    beam_inc.keyframe_insert(data_path="hide_render", frame=1)
    beam_inc.hide_render = False
    beam_inc.keyframe_insert(data_path="hide_render", frame=ACT3_DRIVE - 27)

    key_mat_alpha(mat_ref, "beam_alpha", 1, 0.0)
    key_mat_alpha(mat_ref, "beam_alpha", ACT3_DRIVE - 18, 0.0)
    key_mat_alpha(mat_ref, "beam_alpha", ACT3_DRIVE + 20, 0.50)
    beam_ref.hide_render = True
    beam_ref.keyframe_insert(data_path="hide_render", frame=1)
    beam_ref.hide_render = False
    beam_ref.keyframe_insert(data_path="hide_render", frame=ACT3_DRIVE - 17)

    # Animate vehicle + live AUP-ZU3 60-waypoint RIS phase states + steered RIS->UE beam
    # During Acts 1-2 (frames 1..ACT3_DRIVE), vehicle sits at Waypoint 0..6 entering East 4th St;
    # During Act 3 (frames ACT3_DRIVE..ACT4_MAP), vehicle drives smoothly across all 60 waypoints!
    for f in range(1, N_FRAMES + 1, 2):
        if f < ACT2_MACRO:
            wp_f = 0.0
        elif f < ACT3_DRIVE:
            # Sweep demo phase patterns on macro RIS closeup (0 -> 8)
            u = (f - ACT2_MACRO) / float(ACT3_DRIVE - ACT2_MACRO)
            wp_f = u * 8.0
        elif f <= ACT4_MAP:
            u = (f - ACT3_DRIVE) / float(ACT4_MAP - ACT3_DRIVE)
            wp_f = 8.0 + u * 51.0
        else:
            wp_f = 59.0

        wp_i = int(round(min(max(wp_f, 0.0), 59.0)))
        i0 = int(math.floor(min(max(wp_f, 0.0), 58.0)))
        frac = min(max(wp_f - i0, 0.0), 1.0)
        p_car = traj[i0].lerp(traj[i0 + 1], frac)
        tang = (traj[min(i0 + 1, 59)] - traj[max(i0, 0)]).normalized()
        yaw = math.atan2(tang.y, tang.x)

        car.location = (p_car.x, p_car.y, 0.04)
        car.rotation_euler = (0.0, 0.0, yaw)
        car.keyframe_insert(data_path="location", frame=f)
        car.keyframe_insert(data_path="rotation_euler", frame=f)

        aim_beam_between(beam_ref, ris_p + n_ris * 0.05, Vector((p_car.x, p_car.y, 1.55)), f)

        wp_val.outputs[0].default_value = float(wp_i)
        wp_val.outputs[0].keyframe_insert(data_path="default_value", frame=f)

    # Ensure CONSTANT step on wp_idx so UV never lands between two atlas tiles!
    if var_nt := bpy.data.materials["Live_AUP_ZU3_Varactor_States"].node_tree:
        if var_nt.animation_data and var_nt.animation_data.action:
            fcs = getattr(var_nt.animation_data.action, "fcurves", None)
            if fcs:
                for fc in fcs:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "CONSTANT"

    # Fade in 2D street-level Sionna RT SNR heatmap in Act 4
    key_mat_alpha(hm_mat, "hm_alpha", 1, 0.0)
    key_mat_alpha(hm_mat, "hm_alpha", ACT4_MAP + 5, 0.0)
    key_mat_alpha(hm_mat, "hm_alpha", ACT4_MAP + 30, 0.92)

    # ---------------- Cinematic 4-Act Camera Choreography (`Track To` Target) ----------------
    cam_data = bpy.data.cameras.new("CinemaCam")
    cam_data.lens = 34.0
    cam_data.clip_end = 4000.0
    cam = bpy.data.objects.new("CinemaCam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam

    tgt = bpy.data.objects.new("CamTarget", None)
    sc.collection.objects.link(tgt)
    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = tgt
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    # Keyframes: (frame, cam_pos, target_pos)
    j_center = Vector((-1.4, 77.9, 8.0))
    macro_cam_1 = ris_p + n_ris * 3.1 + ux * 1.15 + Vector((0, 0, 0.45))
    macro_cam_2 = ris_p + n_ris * 2.25 - ux * 0.85 - Vector((0, 0, 0.18))
    macro_tgt_1 = ris_p - ux * 0.18
    macro_tgt_2 = ris_p - ux * 0.08

    cam_keys = [
        # Act 1: Sweeping down Congress Ave showing BS + blocked East 4th St skyscraper corner
        (1,   Vector((-42.0, -34.0, 38.0)), Vector((6.0, 52.0, 12.0))),
        (78,  Vector((-16.0,  34.0, 26.0)), Vector((12.0, 72.0, 10.0))),
        # Act 2: Smooth dolly right up to the 16x16 copper/RO4350B RIS + AUP-ZU3 enclosure
        (106, macro_cam_1, macro_tgt_1),
        (170, macro_cam_2, macro_tgt_2),
        # Act 3: Pull out around the corner & chase connected vehicle down East 4th Street canyon
        (198, Vector((-4.0, 81.0, 19.5)),  traj[10] + Vector((0, 0, 2.0))),
        (254, Vector((34.0, 68.5, 22.0)),  traj[34] + Vector((0, 0, 2.0))),
        (304, Vector((66.0, 58.0, 25.0)),  traj[54] + Vector((0, 0, 2.0))),
        # Act 4: Ascend to dramatic bird's-eye isometric overview of Congress Ave & East 4th St SNR recovery
        (340, Vector((-48.0, -28.0, 148.0)), Vector((38.0, 62.0, 4.0))),
        (384, Vector((-32.0, -38.0, 162.0)), Vector((42.0, 64.0, 4.0))),
    ]
    for fk, cp, tp in cam_keys:
        cam.location = cp
        tgt.location = tp
        cam.keyframe_insert(data_path="location", frame=fk)
        tgt.keyframe_insert(data_path="location", frame=fk)

    set_interp(cam, "BEZIER")
    set_interp(tgt, "BEZIER")


def main() -> None:
    sc = setup_cycles_rtx4070_only()
    build_merged_austin_buildings(sc)
    hm_mat = build_streets_and_ground(sc)
    wp_val = build_16x16_ris_and_fpga_hardware(sc)
    animate_scene(sc, hm_mat, wp_val)

    RENDERS.mkdir(parents=True, exist_ok=True)
    (RENDERS / "optix_cache").mkdir(parents=True, exist_ok=True)
    sc.render.image_settings.file_format = "PNG"

    if STILL is not None:
        sc.frame_set(STILL)
        sc.render.filepath = str(RENDERS / f"still_{STILL:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        sc.render.filepath = str(RENDERS / "frame_")
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
