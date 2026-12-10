
use bevy::asset::{AssetId, Assets, Handle};
use bevy::camera::visibility::InheritedVisibility;
use bevy::ecs::query::Without;
use bevy::ecs::resource::Resource;
use bevy::ecs::system::{Query, Res, ResMut};
use bevy::image::Image;
use bevy::material::AlphaMode;
use bevy::mesh::skinning::SkinnedMesh;
use bevy::mesh::{Mesh, Mesh3d};
use bevy::pbr::{MeshMaterial3d, StandardMaterial};
use bevy::render::render_resource::TextureFormat;
use bevy::transform::components::GlobalTransform;

use crate::snapshot::{AstcBlock, DecodedTextureCache, ExtractedMesh, ExtractedTexture};
pub type Q<'w, 's, D, F = ()> = Query<'w, 's, D, F>;

pub type MeshChanged = (
    Without<SkinnedMesh>,
    bevy::ecs::query::Or<(
        bevy::ecs::query::Changed<GlobalTransform>,
        bevy::ecs::query::Changed<MeshMaterial3d<StandardMaterial>>,
        bevy::ecs::query::Changed<InheritedVisibility>,
        bevy::ecs::query::Changed<Mesh3d>,
    )>,
);

pub type MeshExtractParams<'w, 's, F> = (
    Q<
        'w,
        's,
        (
            bevy::ecs::entity::Entity,
            &'static Mesh3d,
            &'static MeshMaterial3d<StandardMaterial>,
            &'static GlobalTransform,
            &'static InheritedVisibility,
            // The windowed build keeps the weapon and hands on their own
            // layer; the scope has to be told the same thing or it renders
            // the gun inside its own eyepiece.
            Option<&'static bevy::camera::visibility::RenderLayers>,
        ),
        F,
    >,
    Res<'w, Assets<Mesh>>,
    Res<'w, Assets<StandardMaterial>>,
    Res<'w, Assets<Image>>,
    ResMut<'w, DecodedTextureCache>,
);

#[derive(Resource, Default)]
pub struct StaticMeshCache {
    pub entries: Vec<ExtractedMesh>,
    pub slot_of: std::collections::HashMap<bevy::ecs::entity::Entity, usize>,
    pub free_slots: Vec<usize>,
    pub awaiting_textures: std::collections::HashSet<bevy::ecs::entity::Entity>,
    /// Slots written since the host last drained this. The renderer holds the
    /// rest from previous frames, so only these need to cross.
    pub dirty: Vec<usize>,
    /// How many live slots name each decoded texture. An entity leaving frees
    /// nothing while another still names the same asset, which is why the
    /// trigger for dropping one cannot be "a slot emptied".
    pub texture_refs: std::collections::HashMap<AssetId<Image>, u32>,
    /// Ids whose count reached zero, waiting to be dropped from the decoded
    /// cache. Drained by the host each extraction.
    pub released_textures: Vec<AssetId<Image>>,
}

impl StaticMeshCache {
    /// Counts a mesh's textures as used by one more slot. Always called
    /// before the slot it replaces is released, so an id the outgoing and
    /// incoming meshes share never passes through zero.
    pub fn retain_textures(&mut self, mesh: &ExtractedMesh) {
        for id in texture_ids(mesh).into_iter().flatten() {
            *self.texture_refs.entry(id).or_insert(0) += 1;
        }
    }

    /// Counts a slot's textures as used by one fewer slot, listing whatever
    /// reaches nobody in `released_textures`.
    pub fn release_slot_textures(&mut self, slot: usize) {
        for id in texture_ids(&self.entries[slot]).into_iter().flatten() {
            let Some(count) = self.texture_refs.get_mut(&id) else { continue };
            *count -= 1;
            if *count == 0 {
                self.texture_refs.remove(&id);
                self.released_textures.push(id);
            }
        }
    }
}

fn texture_ids(mesh: &ExtractedMesh) -> [Option<AssetId<Image>>; 2] {
    [mesh.texture.as_ref().map(|t| t.id), mesh.normal_texture.as_ref().map(|t| t.id)]
}

pub fn decode_texture(
    handle: &Handle<Image>,
    images: &Assets<Image>,
    texture_cache: &mut DecodedTextureCache,
    already_uploaded: &impl Fn(AssetId<Image>) -> bool,
) -> Option<ExtractedTexture> {
    if let Some(cached) = texture_cache.0.get(&handle.id()) {
        return Some(cached.clone());
    }
    let image = images.get(handle)?;
    // The host still holds this one, so every byte copied out below would be
    // thrown away unread -- the same deal geometry_already_uploaded strikes.
    // Deliberately not cached: an empty payload stored here would be uploaded
    // as the texture itself if the host ever did drop it.
    if already_uploaded(handle.id()) {
        return Some(ExtractedTexture {
            id: handle.id(),
            width: image.texture_descriptor.size.width,
            height: image.texture_descriptor.size.height,
            rgba: std::sync::Arc::from([].as_slice()),
            astc: None,
            mip_level_count: 1,
        });
    }
    let data = image.data.as_ref()?;
    use bevy::render::render_resource::{AstcBlock as B, AstcChannel};
    let mut astc = None;
    let rgba: std::sync::Arc<[u8]> = match image.texture_descriptor.format {
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Rgba8Unorm => std::sync::Arc::from(data.as_slice()),
        TextureFormat::Bgra8UnormSrgb | TextureFormat::Bgra8Unorm => {
            let mut swapped = data.clone();
            for pixel in swapped.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
            std::sync::Arc::from(swapped.as_slice())
        }
        // Every decal in the game is a 16-bit PNG, and with no path here they
        // all drew untextured -- a white square where a blood splatter or a
        // bullet hole should be, since the shape lives entirely in the alpha.
        TextureFormat::Rgba16Unorm | TextureFormat::Rgba16Float => {
            let narrowed: Vec<u8> = data.chunks_exact(2).map(|pair| pair[1]).collect();
            std::sync::Arc::from(narrowed.as_slice())
        }
        // Straight through. Returning None here is what left every ASTC
        // texture unextracted and the map drawing in its fallback colour.
        TextureFormat::Astc { block, channel } => {
            let srgb = channel == AstcChannel::UnormSrgb;
            astc = Some(match block {
                B::B4x4 => AstcBlock::B4x4 { srgb },
                B::B6x6 => AstcBlock::B6x6 { srgb },
                B::B8x8 => AstcBlock::B8x8 { srgb },
                _ => return None,
            });
            std::sync::Arc::from(data.as_slice())
        }
        other => {
            // Named once per format rather than per frame: a texture silently
            // dropped here shows up as a grey mesh and nothing else.
            use std::sync::Mutex;
            static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
            let name = format!("{other:?}");
            let mut seen = SEEN.lock().unwrap();
            if !seen.contains(&name) {
                eprintln!("[extract] no path for texture format {name}, drawing untextured");
                seen.push(name);
            }
            return None;
        }
    };
    let extracted = ExtractedTexture {
        id: handle.id(),
        width: image.texture_descriptor.size.width,
        height: image.texture_descriptor.size.height,
        rgba,
        astc,
        // Only the ASTC path hands these over untouched; the conversions above
        // produce level zero alone and upload_texture builds the rest.
        mip_level_count: if astc.is_some() { image.texture_descriptor.mip_level_count.max(1) } else { 1 },
    };
    texture_cache.0.insert(handle.id(), extracted.clone());
    Some(extracted)
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub fn store_extracted_mesh(
    cache: &mut StaticMeshCache,
    entity: bevy::ecs::entity::Entity,
    mesh3d: &Mesh3d,
    material3d: &MeshMaterial3d<StandardMaterial>,
    transform: &GlobalTransform,
    visibility: &InheritedVisibility,
    meshes: &Assets<Mesh>,
    materials: &Assets<StandardMaterial>,
    images: &Assets<Image>,
    texture_cache: &mut DecodedTextureCache,
    geometry_already_uploaded: &impl Fn(AssetId<Mesh>) -> bool,
    texture_already_uploaded: &impl Fn(AssetId<Image>) -> bool,
    viewmodel: bool,
    reticle: bool,
    // Runs on the finished mesh before it is cached. The host uses it to
    // attach the map's baked lightmap, which this crate knows nothing about --
    // it is not in the glTF and not in any Bevy component, and to set
    // `defocus`, which is a fact about the game's sights.
    //
    // It is given the entity because both of those are per-entity decisions
    // and `ExtractedMesh` does not carry the entity it came from.
    decorate: &impl Fn(bevy::ecs::entity::Entity, &mut ExtractedMesh),
) {
    let slot = cache.slot_of.get(&entity).copied();
    let previous = slot.and_then(|slot| cache.entries.get(slot));
    let Some((extracted, textures_pending)) = extract_one_mesh(
        mesh3d, material3d, transform, visibility, meshes, materials, images,
        texture_cache, geometry_already_uploaded, texture_already_uploaded, previous, viewmodel,
        reticle,
    ) else {
        return;
    };
    let mut extracted = extracted;
    decorate(entity, &mut extracted);
    if textures_pending {
        cache.awaiting_textures.insert(entity);
    } else {
        cache.awaiting_textures.remove(&entity);
    }
    cache.retain_textures(&extracted);
    match slot {
        Some(slot) => {
            // The outgoing mesh usually names the same textures as the one
            // replacing it, and releasing before retaining would take their
            // count to zero and throw away a decode that is still wanted.
            cache.release_slot_textures(slot);
            cache.entries[slot] = extracted;
            cache.dirty.push(slot);
        }
        None => match cache.free_slots.pop() {
            // A freed slot was released when its entity left, so there is
            // nothing of the previous occupant's left to count down.
            Some(slot) => {
                cache.slot_of.insert(entity, slot);
                cache.entries[slot] = extracted;
                cache.dirty.push(slot);
            }
            None => {
                cache.slot_of.insert(entity, cache.entries.len());
                cache.dirty.push(cache.entries.len());
                cache.entries.push(extracted);
            }
        },
    }
}

pub fn extract_one_mesh(
    mesh3d: &Mesh3d,
    material3d: &MeshMaterial3d<StandardMaterial>,
    transform: &GlobalTransform,
    visibility: &InheritedVisibility,
    meshes: &Assets<Mesh>,
    materials: &Assets<StandardMaterial>,
    images: &Assets<Image>,
    texture_cache: &mut DecodedTextureCache,
    geometry_already_uploaded: &impl Fn(AssetId<Mesh>) -> bool,
    texture_already_uploaded: &impl Fn(AssetId<Image>) -> bool,
    previous: Option<&ExtractedMesh>,
    viewmodel: bool,
    reticle: bool,
) -> Option<(ExtractedMesh, bool)> {
    let material = materials.get(&material3d.0)?;
    let mesh_id = mesh3d.id();

    let (positions, normals, uvs, tangents, indices) = if geometry_already_uploaded(mesh_id) {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
    } else {
        let mesh = meshes.get(&mesh3d.0)?;
        let positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(bevy::mesh::VertexAttributeValues::Float32x3(p)) => p.clone(),
            _ => return None,
        };
        let normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
            Some(bevy::mesh::VertexAttributeValues::Float32x3(n)) => n.clone(),
            _ => Vec::new(),
        };
        let uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0) {
            Some(bevy::mesh::VertexAttributeValues::Float32x2(uv)) => uv.clone(),
            _ => Vec::new(),
        };
        let tangents = match mesh.attribute(Mesh::ATTRIBUTE_TANGENT) {
            Some(bevy::mesh::VertexAttributeValues::Float32x4(t)) => t.clone(),
            _ => Vec::new(),
        };
        let indices = mesh.indices().map(|i| i.iter().map(|v| v as u32).collect()).unwrap_or_default();
        (positions, normals, uvs, tangents, indices)
    };

    let has_tangents = if positions.is_empty() {
        previous.is_some_and(|p| p.normal_texture.is_some())
    } else {
        !tangents.is_empty()
    };
    let texture = material
        .base_color_texture
        .as_ref()
        .and_then(|handle| decode_texture(handle, images, texture_cache, texture_already_uploaded));
    let normal_texture = has_tangents
        .then(|| {
            material
                .normal_map_texture
                .as_ref()
                .and_then(|handle| decode_texture(handle, images, texture_cache, texture_already_uploaded))
        })
        .flatten();

    let textures_pending = material.base_color_texture.is_some() && texture.is_none()
        || has_tangents && material.normal_map_texture.is_some() && normal_texture.is_none();

    Some((ExtractedMesh {
        // Filled in afterwards by whoever has the baked atlas; the glTF knows
        // nothing about it.
        uv2: Vec::new(),
        viewmodel,
        reticle,
        // Off unless the host's `decorate` turns it on.
        defocus: 0.0,
        focus: 0.0,
        positions,
        normals,
        uvs,
        indices,
        base_color: {
            let s = material.base_color.to_srgba();
            [s.red, s.green, s.blue, s.alpha]
        },
        emissive: [
            material.emissive.red,
            material.emissive.green,
            material.emissive.blue,
            material.emissive.alpha,
        ],
        metallic: material.metallic,
        roughness: material.perceptual_roughness,
        texture,
        tangents,
        normal_texture,
        transform: transform.compute_transform(),
        visible: visibility.get(),
        is_blend: matches!(
            material.alpha_mode,
            AlphaMode::Blend | AlphaMode::Premultiplied | AlphaMode::Add | AlphaMode::Multiply
        ),
        mesh_id,
    }, textures_pending))
}



