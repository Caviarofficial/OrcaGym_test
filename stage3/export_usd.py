"""Build local OrcaLab import candidates from the standalone LIBERO assets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import mujoco
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

from stage3.rigid_inertia import welded_inertia


def vec(values):
    return Gf.Vec3f(*map(float, values))


def orientation(matrix):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(matrix).ravel())
    return Gf.Quatf(float(quat[0]), vec(quat[1:]))


def pose(prim, position, rotation):
    transform = UsdGeom.Xformable(prim)
    transform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    transform.AddOrientOp(UsdGeom.XformOp.PrecisionFloat).Set(orientation(rotation))


def geom_schema(stage, path, model, index, collision):
    kind = model.geom_type[index]
    size = model.geom_size[index]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[index]
        start = model.mesh_vertadr[mesh]
        points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[start:start + model.mesh_facenum[mesh]]
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreateSubdivisionSchemeAttr("none")
        shape.CreatePointsAttr([vec(point) for point in points])
        shape.CreateFaceVertexCountsAttr([3] * len(faces))
        shape.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        if collision:
            UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    elif kind == mujoco.mjtGeom.mjGEOM_BOX:
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.0)
        return shape, size
    elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(float(size[0]))
    elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER or kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        schema = UsdGeom.Cylinder if kind == mujoco.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule
        shape = schema.Define(stage, path)
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(float(size[0]))
        shape.CreateHeightAttr(float(2 * size[1]))
    else:
        raise ValueError(f"Unsupported geometry type {kind}: {model.geom(index).name}")
    return shape, None


def rigid_owner(model, body):
    while body and not model.body_jntnum[body]:
        body = model.body_parentid[body]
    return int(body)


def bind_texture(stage, root_path, shape, model, index, output):
    material_id = model.geom_matid[index]
    if material_id < 0 or model.geom_type[index] != mujoco.mjtGeom.mjGEOM_MESH:
        return False
    texture_id = model.mat_texid[material_id, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)]
    mesh = model.geom_dataid[index]
    if texture_id < 0 or model.mesh_texcoordadr[mesh] < 0:
        return False
    first_face = model.mesh_faceadr[mesh]
    last_face = first_face + model.mesh_facenum[mesh]
    indices = model.mesh_facetexcoord[first_face:last_face].ravel()
    if (indices < 0).any():
        raise ValueError(f"Textured mesh has missing UV indices: {model.geom(index).name}")
    first_uv = model.mesh_texcoordadr[mesh]
    uv = model.mesh_texcoord[first_uv + indices] * model.mat_texrepeat[material_id]
    st = UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.faceVarying)
    st.Set([Gf.Vec2f(*map(float, pair)) for pair in uv])
    material_path = root_path.AppendPath(f"materials/material_{material_id}")
    material = UsdShade.Material.Get(stage, material_path)
    if not material:
        pixels = model.tex_data
        start = model.tex_adr[texture_id]
        height, width, channels = (int(array[texture_id]) for array in
                                   (model.tex_height, model.tex_width, model.tex_nchannel))
        image = pixels[start:start + height * width * channels].reshape(height, width, channels)
        texture = output.with_name(f"{output.stem}_texture_{texture_id}.png")
        Image.fromarray(image).save(texture)
        material = UsdShade.Material.Define(stage, material_path)
        preview = UsdShade.Shader.Define(stage, material_path.AppendChild("preview"))
        preview.CreateIdAttr("UsdPreviewSurface")
        preview.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(model.mat_roughness[material_id]))
        reader = UsdShade.Shader.Define(stage, material_path.AppendChild("st"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        sample = UsdShade.Shader.Define(stage, material_path.AppendChild("texture"))
        sample.CreateIdAttr("UsdUVTexture")
        sample.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture.name))
        sample.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        preview.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            sample.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        material.CreateSurfaceOutput().ConnectToSource(
            preview.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    return True


def build_model(model, name, output, shared_joint_frame=False, mjc_controls=False):
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/" + Tf.MakeValidIdentifier(name)).GetPrim()
    stage.SetDefaultPrim(root)
    rigid = {i for i in range(1, model.nbody) if model.body_jntnum[i]}
    paths = {0: root.GetPath()}
    root_rotation = data.xmat[1].reshape(3, 3)
    root_position = data.xpos[1]
    for body in range(1, model.nbody):
        anchor = 0 if body in rigid else rigid_owner(model, body)
        path = paths[anchor].AppendChild(Tf.MakeValidIdentifier(model.body(body).name))
        paths[body] = path
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        rotation = data.xmat[anchor].reshape(3, 3) if anchor else root_rotation
        position = data.xpos[anchor] if anchor else root_position
        pose(prim, rotation.T @ (data.xpos[body] - position),
             rotation.T @ data.xmat[body].reshape(3, 3))
        if body in rigid:
            UsdPhysics.RigidBodyAPI.Apply(prim)
            inertia = UsdPhysics.MassAPI.Apply(prim)
            _, mass, center, moments, quat = welded_inertia(model, data, body)
            inertia.CreateMassAttr(mass)
            inertia.CreateDiagonalInertiaAttr(vec(moments))
            inertia.CreateCenterOfMassAttr(vec(center))
            inertia.CreatePrincipalAxesAttr(Gf.Quatf(float(quat[0]), vec(quat[1:])))
    counts = dict(visual=0, textured_meshes=0, collision=0, joints=0)
    for i in range(model.ngeom):
        body = int(model.geom_bodyid[i])
        collision = bool(model.geom_contype[i] or model.geom_conaffinity[i])
        # The CPU reference excludes group zero from display. A visible
        # collider must be authored twice so the importer can filter guide
        # rendering while retaining the collision shape.
        usages = []
        if collision:
            usages.append(True)
        if model.geom_group[i] != 0:
            usages.append(False)
        for collision_use in usages:
            owner = rigid_owner(model, body) if collision_use else body
            rotation = data.xmat[owner].reshape(3, 3) if owner else root_rotation
            position = data.xpos[owner] if owner else root_position
            geom_name = model.geom(i).name or f"geom_{i}"
            name_prefix = "collision_" if collision_use else "visual_"
            path = paths[owner].AppendChild(Tf.MakeValidIdentifier(name_prefix + geom_name))
            shape, scale = geom_schema(stage, path, model, i, collision_use)
            prim = shape.GetPrim()
            pose(prim, rotation.T @ (data.geom_xpos[i] - position),
                 rotation.T @ data.geom_xmat[i].reshape(3, 3))
            if scale is not None:
                UsdGeom.Xformable(prim).AddScaleOp().Set(vec(scale))
            if collision_use:
                UsdPhysics.CollisionAPI.Apply(prim)
                shape.CreatePurposeAttr(UsdGeom.Tokens.guide)
                counts["collision"] += 1
            else:
                material = model.geom_matid[i]
                rgba = model.mat_rgba[material] if material >= 0 else model.geom_rgba[i]
                shape.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([vec(rgba[:3])])
                counts["visual"] += 1
                counts["textured_meshes"] += bind_texture(stage, root.GetPath(), shape, model, i, output)
    for i in range(model.njnt):
        kind = model.jnt_type[i]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            continue
        parent = int(model.body_parentid[model.jnt_bodyid[i]])
        author_joint(stage, root.GetPath(), paths, rigid_owner(model, parent), model, data, i, shared_joint_frame)
        counts["joints"] += 1
    if mjc_controls:
        author_mjc_controls(stage, root.GetPath(), paths, model, data)
    stage.GetRootLayer().Export(str(output))
    reopened = Usd.Stage.Open(str(output))
    if not reopened.GetDefaultPrim():
        raise ValueError(f"Invalid native import candidate: {output}")
    return counts


def author_joint(stage, base, paths, parent, model, data, index, shared_joint_frame=False):
    kind = model.jnt_type[index]
    path = base.AppendChild(Tf.MakeValidIdentifier("joint_" + model.joint(index).name))
    if kind == mujoco.mjtJoint.mjJNT_SLIDE:
        joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        limits = model.jnt_range[index]
    elif kind == mujoco.mjtJoint.mjJNT_HINGE:
        joint = UsdPhysics.RevoluteJoint.Define(stage, path)
        limits = np.degrees(model.jnt_range[index])
    else:
        raise ValueError(f"Unsupported joint {model.joint(index).name}: {kind}")
    joint.CreateAxisAttr("X")
    joint.CreateCollisionEnabledAttr(False)
    if model.jnt_limited[index]:
        joint.CreateLowerLimitAttr(float(limits[0]))
        joint.CreateUpperLimitAttr(float(limits[1]))
    child = int(model.jnt_bodyid[index])
    for number, body in enumerate((parent, child)):
        frame = data.xmat[body].reshape(3, 3) if body else data.xmat[1].reshape(3, 3)
        origin = data.xpos[body] if body else data.xpos[1]
        axis = frame.T @ data.xaxis[index]
        local = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*map(float, axis))).GetQuat()
        getattr(joint, f"CreateBody{number}Rel")().SetTargets([paths[body]])
        getattr(joint, f"CreateLocalPos{number}Attr")().Set(vec(frame.T @ (data.xanchor[index] - origin)))
        if shared_joint_frame:
            # Use one world orientation so the two joint frames have identical roll.
            world = Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*map(float, data.xaxis[index]))).GetQuat()
            basis = np.empty(9)
            quaternion = np.r_[world.GetReal(), list(world.GetImaginary())]
            mujoco.mju_quat2Mat(basis, quaternion)
            local = orientation(frame.T @ basis.reshape(3, 3))
        getattr(joint, f"CreateLocalRot{number}Attr")().Set(Gf.Quatf(local))


def author_mjc_controls(stage, base, paths, model, data):
    """Author the MuJoCo USD schema for the Panda control import experiment."""
    UsdPhysics.Scene.Define(stage, base.AppendChild("physics_scene")).GetPrim().AddAppliedSchema("MjcSceneAPI")
    for i in range(model.nu):
        name = model.actuator(i).name
        if (model.actuator_trntype[i] != 0 or model.actuator_dyntype[i] != 0
                or model.actuator_gaintype[i] != 0 or model.actuator_biastype[i] not in (0, 1)):
            raise ValueError(f"Unsupported actuator for MuJoCo USD export: {name}")
        joint = model.joint(int(model.actuator_trnid[i, 0])).name
        target = base.AppendChild(Tf.MakeValidIdentifier("joint_" + joint))
        prim = stage.DefinePrim(base.AppendChild(Tf.MakeValidIdentifier(name)), "MjcActuator")
        prim.CreateRelationship("mjc:target").SetTargets([target])
        attrs = {"mjc:dynType": (Sdf.ValueTypeNames.Token, "none"),
                 "mjc:gainType": (Sdf.ValueTypeNames.Token, "fixed"),
                 "mjc:biasType": (Sdf.ValueTypeNames.Token, "affine" if model.actuator_biastype[i] else "none"),
                 "mjc:gear": (Sdf.ValueTypeNames.DoubleArray, model.actuator_gear[i].tolist()),
                 "mjc:gainPrm": (Sdf.ValueTypeNames.DoubleArray, model.actuator_gainprm[i].tolist()),
                 "mjc:biasPrm": (Sdf.ValueTypeNames.DoubleArray, model.actuator_biasprm[i].tolist())}
        for label, limits, active in (
                ("ctrl", model.actuator_ctrlrange[i], model.actuator_ctrllimited[i]),
                ("force", model.actuator_forcerange[i], model.actuator_forcelimited[i])):
            attrs[f"mjc:{label}Limited"] = (Sdf.ValueTypeNames.Token, "true" if active else "false")
            if active:
                for name_bound, value in zip(("min", "max"), limits, strict=True):
                    attrs[f"mjc:{label}Range:{name_bound}"] = (Sdf.ValueTypeNames.Double, float(value))
        for key, (value_type, value) in attrs.items():
            prim.CreateAttribute(key, value_type, custom=False).Set(value)
    for i in range(model.nsite):
        name = model.site(i).name
        if name != "gripper0_grip_site":
            continue
        owner = rigid_owner(model, int(model.site_bodyid[i]))
        frame = data.xmat[owner].reshape(3, 3)
        shape = UsdGeom.Sphere.Define(stage, paths[owner].AppendChild(name))
        shape.CreateRadiusAttr(float(model.site_size[i, 0]))
        shape.GetPrim().AddAppliedSchema("MjcSiteAPI")
        shape.GetPrim().AddAppliedSchema("NewtonSiteAPI")
        pose(shape.GetPrim(), frame.T @ (data.site_xpos[i] - data.xpos[owner]),
             frame.T @ data.site_xmat[i].reshape(3, 3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--shared-joint-frame", action="store_true")
    parser.add_argument("--mjc-controls", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        with TemporaryDirectory() as folder, ZipFile(args.catalog / f"{name}.zip") as archive:
            archive.extractall(folder)
            model = mujoco.MjModel.from_xml_path(str(Path(folder) / (name + ".xml")))
            print(name, build_model(model, name, args.output / f"{name}.usda", args.shared_joint_frame, args.mjc_controls), flush=True)


if __name__ == "__main__":
    main()
