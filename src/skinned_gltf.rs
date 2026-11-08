
use metal::{Device, MTLResourceOptions};

pub type Mat4 = [[f32; 4]; 4];

pub fn mat4_identity() -> Mat4 {
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
}

pub fn mat4_mul(a: Mat4, b: Mat4) -> Mat4 {
    let mut out = mat4_identity();
    for col in 0..4 {
        for row in 0..4 {
            out[col][row] =
                a[0][row] * b[col][0] + a[1][row] * b[col][1] + a[2][row] * b[col][2] + a[3][row] * b[col][3];
        }
    }
    out
}

fn mat4_from_trs(t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Mat4 {
    let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    [
        [(1.0 - (yy + zz)) * s[0], (xy + wz) * s[0], (xz - wy) * s[0], 0.0],
        [(xy - wz) * s[1], (1.0 - (xx + zz)) * s[1], (yz + wx) * s[1], 0.0],
        [(xz + wy) * s[2], (yz - wx) * s[2], (1.0 - (xx + yy)) * s[2], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]
}

fn quat_normalize(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 1e-6 { [q[0] / len, q[1] / len, q[2] / len, q[3] / len] } else { [0.0, 0.0, 0.0, 1.0] }
}

fn quat_nlerp(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    let dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let b = if dot < 0.0 { [-b[0], -b[1], -b[2], -b[3]] } else { b };
    quat_normalize([
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
        a[3] + (b[3] - a[3]) * t,
    ])
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Per-vertex tangents from the UV gradient, for a mesh that shipped none.
///
/// One tangent per triangle, accumulated at its three corners and normalised
/// at the end, so a vertex shared by several faces gets the average rather
/// than whichever face happened to be last. Gram-Schmidt against the normal
/// afterwards keeps the basis orthogonal; handedness comes from whether the
/// bitangent the UVs imply agrees with the one the cross product gives.
fn derive_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let mut tan = vec![[0.0f32; 3]; positions.len()];
    let mut bitan = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= positions.len() || i1 >= positions.len() || i2 >= positions.len() {
            continue;
        }
        let (p0, p1, p2) = (positions[i0], positions[i1], positions[i2]);
        let (w0, w1, w2) = (uvs[i0], uvs[i1], uvs[i2]);
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let (du1, dv1) = (w1[0] - w0[0], w1[1] - w0[1]);
        let (du2, dv2) = (w2[0] - w0[0], w2[1] - w0[1]);
        let det = du1 * dv2 - du2 * dv1;
        // A degenerate UV triangle says nothing about direction; skipping it
        // leaves the corners to whatever their other faces contribute.
        if det.abs() < 1e-12 {
            continue;
        }
        let r = 1.0 / det;
        let t = [
            (e1[0] * dv2 - e2[0] * dv1) * r,
            (e1[1] * dv2 - e2[1] * dv1) * r,
            (e1[2] * dv2 - e2[2] * dv1) * r,
        ];
        let b = [
            (e2[0] * du1 - e1[0] * du2) * r,
            (e2[1] * du1 - e1[1] * du2) * r,
            (e2[2] * du1 - e1[2] * du2) * r,
        ];
        for &i in &[i0, i1, i2] {
            for k in 0..3 {
                tan[i][k] += t[k];
                bitan[i][k] += b[k];
            }
        }
    }

    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    (0..positions.len())
        .map(|i| {
            let n = normals[i];
            let t = tan[i];
            let projected = [
                t[0] - n[0] * dot(n, t),
                t[1] - n[1] * dot(n, t),
                t[2] - n[2] * dot(n, t),
            ];
            let length = dot(projected, projected).sqrt();
            if length < 1e-8 {
                // Nothing usable: any vector across the normal will do, and
                // a flat normal map reads the same whichever one it is.
                let fallback = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                let t = cross(n, fallback);
                return [t[0], t[1], t[2], 1.0];
            }
            let t = [projected[0] / length, projected[1] / length, projected[2] / length];
            let handedness = if dot(cross(n, t), bitan[i]) < 0.0 { -1.0 } else { 1.0 };
            [t[0], t[1], t[2], handedness]
        })
        .collect()
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SkinnedVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    /// xyz the tangent, w the handedness of the bitangent. Appended, so
    /// every offset before it still lines up with the shader's own Vertex.
    pub tangent: [f32; 4],
}

pub struct SkinnedMesh {
    pub vertex_buffer: metal::Buffer,
    pub index_buffer: metal::Buffer,
    pub index_count: usize,
    pub base_color_texture: Option<metal::Texture>,
    /// The one the characters have been shipping all along and nothing read.
    /// `None` falls back to the renderer's flat 1x1 in the draw.
    pub normal_texture: Option<metal::Texture>,
    pub base_color_factor: [f32; 4],
}

#[derive(Clone, Copy)]
struct Trs {
    t: [f32; 3],
    r: [f32; 4],
    s: [f32; 3],
}

enum ChannelData {
    Translation(Vec<[f32; 3]>),
    Rotation(Vec<[f32; 4]>),
    Scale(Vec<[f32; 3]>),
}

struct Channel {
    node: usize,
    times: Vec<f32>,
    data: ChannelData,
}

pub struct AnimationClip {
    channels: Vec<Channel>,
    pub duration: f32,
}

pub struct SkinnedModel {
    pub meshes: Vec<SkinnedMesh>,
    pub animations: Vec<AnimationClip>,
    node_count: usize,
    node_children: Vec<Vec<usize>>,
    node_rest_trs: Vec<Trs>,
    scene_roots: Vec<usize>,
    joint_nodes: Vec<usize>,
    inverse_bind_matrices: Vec<Mat4>,
}

impl SkinnedModel {
    /// How many joint matrices a pose for this model has to carry.
    pub fn joint_count(&self) -> usize {
        self.joint_nodes.len()
    }
}

fn sample_channel(times: &[f32], sample_time: f32) -> (usize, usize, f32) {
    if times.len() < 2 {
        return (0, 0, 0.0);
    }
    if sample_time <= times[0] {
        return (0, 0, 0.0);
    }
    if sample_time >= *times.last().unwrap() {
        let last = times.len() - 1;
        return (last, last, 0.0);
    }
    let mut hi = 1;
    while hi < times.len() && times[hi] < sample_time {
        hi += 1;
    }
    let lo = hi - 1;
    let span = (times[hi] - times[lo]).max(1e-6);
    let t = (sample_time - times[lo]) / span;
    (lo, hi, t)
}

impl SkinnedModel {

    pub fn compute_joint_matrices(&self, clip_index: usize, time_secs: f32) -> Vec<Mat4> {
        let mut local_trs = self.node_rest_trs.clone();

        if let Some(clip) = self.animations.get(clip_index) {
            let t = if clip.duration > 0.0 { time_secs.rem_euclid(clip.duration) } else { 0.0 };
            for channel in &clip.channels {
                let (lo, hi, blend) = sample_channel(&channel.times, t);
                let trs = &mut local_trs[channel.node];
                match &channel.data {
                    ChannelData::Translation(values) => trs.t = lerp3(values[lo], values[hi], blend),
                    ChannelData::Rotation(values) => trs.r = quat_nlerp(values[lo], values[hi], blend),
                    ChannelData::Scale(values) => trs.s = lerp3(values[lo], values[hi], blend),
                }
            }
        }

        let mut world = vec![mat4_identity(); self.node_count];
        let mut stack: Vec<(usize, Mat4)> = self.scene_roots.iter().map(|&r| (r, mat4_identity())).collect();
        while let Some((node, parent_world)) = stack.pop() {
            let trs = local_trs[node];
            let local = mat4_from_trs(trs.t, trs.r, trs.s);
            let node_world = mat4_mul(parent_world, local);
            world[node] = node_world;
            for &child in &self.node_children[node] {
                stack.push((child, node_world));
            }
        }

        self.joint_nodes
            .iter()
            .zip(self.inverse_bind_matrices.iter())
            .map(|(&joint_node, &inverse_bind)| mat4_mul(world[joint_node], inverse_bind))
            .collect()
    }
}

fn read_mat4(raw: [[f32; 4]; 4]) -> Mat4 {
    raw
}

/// One glTF image, as a Metal texture. KTX2 goes across as ASTC blocks; a PNG
/// or JPEG is decoded the old way. Returns None rather than failing the model,
/// so a character with one unreadable texture still draws.
fn load_image(
    device: &Device,
    image: &gltf::Image,
    buffers: &[gltf::buffer::Data],
    base: Option<&std::path::Path>,
) -> Option<metal::Texture> {
    let owned;
    let bytes: &[u8] = match image.source() {
        gltf::image::Source::View { view, .. } => {
            let data = &buffers[view.buffer().index()];
            &data[view.offset()..view.offset() + view.length()]
        }
        gltf::image::Source::Uri { uri, .. } => {
            owned = std::fs::read(base?.join(uri)).ok()?;
            &owned
        }
    };

    if let Some(ktx) = super::metal_texture::parse_ktx2(bytes) {
        let levels: Vec<&[u8]> = ktx.levels.iter().map(|r| &bytes[r.clone()]).collect();
        return Some(super::metal_texture::upload_astc_from_levels(
            device,
            ktx.width,
            ktx.height,
            ktx.block,
            &levels,
        ));
    }

    let decoded = image::load_from_memory(bytes).ok()?.to_rgba8();
    let (w, h) = decoded.dimensions();
    Some(super::metal_texture::upload_texture(device, w, h, decoded.as_raw()))
}

pub fn load_skinned_gltf(device: &Device, path: &std::path::Path) -> Option<SkinnedModel> {
    // gltf::import decodes every image eagerly and gives up on the whole file
    // if one is a format it does not know -- which every texture here is, since
    // they are ASTC in KTX2. Buffers are imported on their own and the images
    // handled below, where ASTC can go straight to the GPU.
    let gltf = match gltf::Gltf::open(path) {
        Ok(gltf) => gltf,
        Err(err) => {
            eprintln!("[skinned_gltf] failed to load {path:?}: {err}");
            return None;
        }
    };
    let base = path.parent();
    let blob = gltf.blob.clone();
    let document = gltf.document;
    let buffers = match gltf::import_buffers(&document, base, blob) {
        Ok(buffers) => buffers,
        Err(err) => {
            eprintln!("[skinned_gltf] failed to read buffers of {path:?}: {err}");
            return None;
        }
    };

    let textures: Vec<Option<metal::Texture>> =
        document.images().map(|image| load_image(device, &image, &buffers, base)).collect();

    let node_count = document.nodes().count();
    let mut node_children: Vec<Vec<usize>> = vec![Vec::new(); node_count];
    let mut node_rest_trs: Vec<Trs> = Vec::with_capacity(node_count);
    for node in document.nodes() {
        let (t, r, s) = node.transform().decomposed();
        node_rest_trs.push(Trs { t, r, s });
        for child in node.children() {
            node_children[node.index()].push(child.index());
        }
    }
    let scene_roots: Vec<usize> = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .map(|scene| scene.nodes().map(|n| n.index()).collect())
        .unwrap_or_default();

    let Some(skin) = document.skins().next() else {
        eprintln!("[skinned_gltf] {path:?} has no skin");
        return None;
    };
    let joint_nodes: Vec<usize> = skin.joints().map(|j| j.index()).collect();
    let inverse_bind_matrices: Vec<Mat4> = skin
        .reader(|buffer| Some(&buffers[buffer.index()]))
        .read_inverse_bind_matrices()
        .map(|iter| iter.map(read_mat4).collect())
        .unwrap_or_else(|| vec![mat4_identity(); joint_nodes.len()]);

    let mut animations = Vec::new();
    for animation in document.animations() {
        let mut channels = Vec::new();
        let mut duration = 0.0f32;
        for channel in animation.channels() {
            let node = channel.target().node().index();
            let reader = channel.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(times): Option<Vec<f32>> = reader.read_inputs().map(|it| it.collect()) else { continue };
            if let Some(&last) = times.last() {
                duration = duration.max(last);
            }
            let Some(outputs) = reader.read_outputs() else { continue };
            let data = match outputs {
                gltf::animation::util::ReadOutputs::Translations(it) => ChannelData::Translation(it.collect()),
                gltf::animation::util::ReadOutputs::Rotations(it) => ChannelData::Rotation(it.into_f32().collect()),
                gltf::animation::util::ReadOutputs::Scales(it) => ChannelData::Scale(it.collect()),
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            channels.push(Channel { node, times, data });
        }
        animations.push(AnimationClip { channels, duration });
    }

    let mut meshes = Vec::new();
    for node in document.nodes() {
        if node.skin().is_none() {
            continue;
        }
        let Some(mesh) = node.mesh() else { continue };
        for primitive in mesh.primitives() {
            let reader = primitive.reader(|buffer| Some(&buffers[buffer.index()]));
            let Some(positions): Option<Vec<[f32; 3]>> = reader.read_positions().map(|it| it.collect()) else { continue };
            let normals: Vec<[f32; 3]> =
                reader.read_normals().map(|it| it.collect()).unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|uv| uv.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);
            let joints: Vec<[u16; 4]> = reader
                .read_joints(0)
                .map(|it| it.into_u16().collect())
                .unwrap_or_else(|| vec![[0, 0, 0, 0]; positions.len()]);
            let weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .map(|it| it.into_f32().collect())
                .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; positions.len()]);
            let Some(indices): Option<Vec<u32>> = reader.read_indices().map(|it| it.into_u32().collect()) else { continue };
            if positions.is_empty() || indices.is_empty() {
                continue;
            }

            // Mixamo does not always export tangents, and a normal map
            // without them is a texture read that goes nowhere: the sampled
            // vector is in tangent space and there is no basis to take it
            // out of. Derived from the UV gradient across each triangle and
            // accumulated per vertex when the file has none, which is the
            // same construction glTF's own exporters use.
            let tangents: Vec<[f32; 4]> = match reader.read_tangents() {
                Some(it) => it.collect(),
                None => derive_tangents(&positions, &normals, &uvs, &indices),
            };

            let vertices: Vec<SkinnedVertex> = (0..positions.len())
                .map(|i| SkinnedVertex {
                    position: positions[i],
                    normal: normals[i],
                    uv: uvs[i],
                    joints: joints[i],
                    weights: weights[i],
                    tangent: tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]),
                })
                .collect();

            let vertex_buffer = device.new_buffer_with_data(
                vertices.as_ptr() as *const _,
                (vertices.len() * std::mem::size_of::<SkinnedVertex>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );
            let index_buffer = device.new_buffer_with_data(
                indices.as_ptr() as *const _,
                (indices.len() * std::mem::size_of::<u32>()) as u64,
                MTLResourceOptions::StorageModeShared,
            );

            let pbr = primitive.material().pbr_metallic_roughness();

            let base_color_texture =
                pbr.base_color_texture().and_then(|info| textures.get(info.texture().source().index()).cloned().flatten());
            let normal_texture = primitive
                .material()
                .normal_texture()
                .and_then(|info| textures.get(info.texture().source().index()).cloned().flatten());

            meshes.push(SkinnedMesh {
                vertex_buffer,
                index_buffer,
                index_count: indices.len(),
                base_color_texture,
                normal_texture,
                base_color_factor: pbr.base_color_factor(),
            });
        }
    }

    eprintln!(
        "[skinned_gltf] loaded {} meshes, {} joints, {} animations, {}/{} textures from {path:?}",
        meshes.len(),
        joint_nodes.len(),
        animations.len(),
        textures.iter().filter(|t| t.is_some()).count(),
        textures.len()
    );

    Some(SkinnedModel {
        meshes,
        animations,
        node_count,
        node_children,
        node_rest_trs,
        scene_roots,
        joint_nodes,
        inverse_bind_matrices,
    })
}
