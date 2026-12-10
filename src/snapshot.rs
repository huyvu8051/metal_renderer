
use bevy::asset::AssetId;
use bevy::ecs::resource::Resource;
use bevy::image::Image;
use bevy::mesh::Mesh;
use bevy::transform::components::Transform;
#[derive(Resource, Default)]
pub struct DecodedTextureCache(pub std::collections::HashMap<AssetId<Image>, ExtractedTexture>);

#[derive(Clone)]
pub struct ExtractedTexture {

    pub id: AssetId<Image>,
    pub width: u32,
    pub height: u32,

    /// Either RGBA8 or, when `astc` is set, the ASTC blocks exactly as they
    /// came out of the KTX2 file. Apple GPUs sample ASTC directly, so handing
    /// it over untouched is both cheaper and the only way these load at all --
    /// decoding was never the point of compressing them.
    pub rgba: std::sync::Arc<[u8]>,
    pub astc: Option<AstcBlock>,
    /// Levels present in `rgba`, mip-major, as KTX2 shipped them. One means
    /// level zero only.
    pub mip_level_count: u32,
}

/// The block size, which is all the Metal pixel format needs beyond knowing
/// it is ASTC and whether it is sRGB.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AstcBlock {
    B4x4 { srgb: bool },
    B6x6 { srgb: bool },
    B8x8 { srgb: bool },
}

#[derive(Clone)]
pub struct ExtractedMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,

    pub uvs: Vec<[f32; 2]>,
    /// Lightmap coordinates, one per vertex, or empty. Filled in by the host
    /// from the map's baked atlas -- nothing in the glTF carries it.
    pub uv2: Vec<[f32; 2]>,

    pub indices: Vec<u32>,
    pub base_color: [f32; 4],

    pub emissive: [f32; 4],
    /// Straight off the glTF material. This renderer had one fixed shininess
    /// for everything in the world, so concrete, steel and glass all caught
    /// the light the same way -- and the numbers to tell them apart were
    /// already sitting in the file, unread.
    pub metallic: f32,
    pub roughness: f32,
    pub texture: Option<ExtractedTexture>,

    pub tangents: Vec<[f32; 4]>,

    pub normal_texture: Option<ExtractedTexture>,

    pub transform: Transform,

    pub visible: bool,
    /// True for the weapon and the hands, which the windowed build keeps on
    /// VIEWMODEL_LAYER. The scope looks at the world from a second point of
    /// view and the gun is not part of that world: drawn there it appears
    /// inside its own eyepiece.
    pub viewmodel: bool,
    /// The sight's mark, which rides the eye like the weapon but is not part
    /// of it.
    ///
    /// Clipped to the opening rather than masked by it -- the opposite of
    /// everything else on the weapon's layer. It belongs to the picture, so
    /// it shows inside the circle and is cut outside, where a real one would
    /// be behind the tube wall.
    pub reticle: bool,

    /// How wide the eye is, in metres, for the purpose of looking *past* this
    /// surface. Zero draws it the ordinary way.
    ///
    /// What a shooter sees looking through a holographic sight: the frame
    /// around the glass half disappears, and the thin parts of it disappear
    /// completely while the thick body below stays. That is not blur and it
    /// is not two eyes -- a single camera lens does it, which is the proof
    /// that one viewpoint is enough. It is the aperture. The frame sits a few
    /// centimetres from a pupil several millimetres wide, so it covers only
    /// part of that opening, and light from the target reaches the back of
    /// the eye by going around it. Cover a tenth of the opening and nine
    /// tenths of the target still arrives: the frame reads as one tenth
    /// present.
    ///
    /// Which is why fading it by one number, or by the angle its surface
    /// faces, both looked wrong. Neither is what governs this. What governs
    /// it is how much of the opening the thing blocks, and that depends on
    /// how thick it is -- so the renderer does not approximate it with a
    /// curve. It draws the surface once from each of a ring of points across
    /// the opening and adds the results up, which is the integral itself.
    ///
    /// Set by the host through `store_extracted_mesh`'s `decorate`: which
    /// meshes are a sight's frame is the game's business, not this crate's.
    pub defocus: f32,

    /// Where the eye is focused while looking past it, in metres.
    ///
    /// Per sight rather than one number for the game, because the two cases
    /// are nothing alike. Through a holographic the eye is on the target and
    /// everything on the weapon is hopelessly out of focus. Down irons the
    /// eye is on the *front post*, half a metre away, and what falls out of
    /// focus is the rear notch a hand's breadth from the eye -- which is the
    /// whole of the doctrine for shooting irons, and the reason the notch
    /// reads as wider than it is: blurring eats the metal around the gap, so
    /// the gap opens.
    pub focus: f32,

    pub is_blend: bool,
    pub mesh_id: AssetId<Mesh>,
}

/// The opening the eye looks through, as a disc in world space.
///
/// Stamped into the depth buffer once the world is drawn, with no colour.
/// Everything on the weapon's layer is held back until then and drawn after
/// it, so inside this circle the gun, the arms and the sight all lose the
/// depth test and the world already in the buffer is what stays. Outside it
/// they draw as they always did, which keeps the sight solid when it is
/// looked at rather than through.
///
/// Which is why the disc belongs at the glass and not at the rear mouth of
/// the tube: everything in front of it is what the circle takes, and a disc
/// left at the mouth takes the eyepiece housing with it.
///
/// One extra draw of thirty-two triangles, against a second camera's worth of
/// pass. And it needs no "is the player aiming" test: the disc is real
/// geometry, so a line of sight that goes through the opening sees the world
/// and one that does not sees tube.
///
/// Sent by the host from the fitted sight's own eye socket, because only the
/// host knows which sight is on the weapon and where its glass sits.
pub struct ScopeWindow {
    pub centre: [f32; 3],
    /// Down the bore, pointing away from the eye.
    pub forward: [f32; 3],
    pub radius: f32,
    /// The sight picture: the circle the eye actually sees down the tube,
    /// centred straight ahead of the eye rather than on the glass.
    ///
    /// The two are concentric only while the eye is on the tube's axis. Let
    /// the weapon sway and the glass slides sideways while this stays put,
    /// and the gap between them opens into a crescent on one side -- which
    /// is the black a real scope shows when the head is off the eyepiece.
    pub picture_centre: [f32; 3],
    /// Whether the weapon hides behind this opening.
    ///
    /// True for a tube the eye goes inside. False for a holographic, which
    /// is a pane of glass on a rail: nothing is in the way, so nothing is
    /// held back -- the opening is only there to cut the mark when sway
    /// carries it off the glass.
    pub masks_weapon: bool,
    /// Zero for a sight that has no tube to shadow.
    pub picture_radius: f32,
    /// How deep the black fades in at the rim of the picture, in metres.
    /// Zero leaves the hard edge the depth test gives on its own.
    pub picture_feather: f32,
}

pub struct CameraSnapshot {
    pub eye: [f32; 3],
    pub rotation: [f32; 4],
    pub yaw: f32,
    pub pitch: f32,
    /// Vertical, radians, straight off the camera's own projection. The
    /// renderer used to hardcode 60 degrees against the game's 45, which makes
    /// everything -- the weapon most noticeably -- sit further away than it
    /// should.
    pub fov: f32,

    pub ads_blend: f32,


    pub wall_raise: f32,
}#[derive(Default)]
pub struct RenderSnapshot {
    pub camera: Option<CameraSnapshot>,
    /// Where the depth disc goes, if a sight with a tube is fitted.
    pub scope_window: Option<ScopeWindow>,
    pub skinned_actors: Vec<SkinnedRenderState>,
    /// Only the slots whose mesh actually changed, each paired with its index
    /// into the renderer's persistent draw list. A map that does not move
    /// sends nothing, and the renderer keeps last frame's entries --
    /// desert_swift_metal gets the same thing for free by building its draw
    /// list once at load and never looking at it again.
    pub static_mesh_updates: Vec<(usize, ExtractedMesh)>,
    /// How many slots the host's cache holds, so the renderer can size its
    /// list to match. Slots are reused, so this only grows to a high-water mark.
    pub static_mesh_slots: usize,
    pub light: Option<LightSnapshot>,
    pub sun: Option<SunSnapshot>,
    pub map_msaa_on: bool,

    pub shadow_quality: u8,
    /// Whether zombies, the player and the weapon cast.
    ///
    /// The only runtime casters there are. The map's shadows are baked --
    /// the lightmap's green channel says whether the sun reaches each texel,
    /// and the probe grid says the same for anything standing in the air.
    pub shadow_dynamic: bool,

    pub light_quality: u8,

    pub point_light_quality: u8,

    pub render_resolution_scale: f32,


    pub generic_ui_nodes: Vec<GenericUiNode>,
    pub debug_lines: Vec<DebugLine>,
}

pub struct DebugLine {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub color: [f32; 4],
}

pub struct GenericUiNode {
    pub center: [f32; 2],
    pub size: [f32; 2],
    /// Clockwise radians, matching `UiTransform::rotation`.
    pub rotation: f32,
    pub background_color: Option<[f32; 4]>,
    pub border_color: Option<[f32; 4]>,
    pub border_width: f32,
    /// Treated as a circle, not a rounded rect, when >= half the shorter side.
    pub corner_radius: f32,
    pub text: Option<GenericUiText>,
    pub image: Option<ExtractedTexture>,
    /// `[x, y, w, h]`, inherited from the nearest clipping ancestor (not self).
    pub clip_rect: Option<[f32; 4]>,
    /// Bevy's own computed paint order (honours `GlobalZIndex`/hierarchy); nodes
    /// are emitted sorted by it so painting follows real UI stacking, not spawn order.
    pub stack_index: u32,
}

pub struct GenericUiText {
    pub content: String,
    pub color: [f32; 4],
    pub font_size: f32,
}

pub struct SunSnapshot {

    pub direction: [f32; 3],
    pub color: [f32; 3],
}

pub struct LightSnapshot {
    pub position: [f32; 3],

    pub color: [f32; 3],
    pub range: f32,
    /// Lumens, as the host authored them. The renderer divides by
    /// `POINT_LIGHT_REFERENCE_LUMENS` to get a gain, so a host that does not
    /// think in lumens can send that constant and mean "normal".
    ///
    /// Brightness used to live entirely in `color`, which tops out at one --
    /// so a muzzle flash and a candle lit a wall identically.
    pub intensity: f32,
    /// What the game said about this light casting shadows. The renderer used
    /// to decide that for itself from `range`, which meant it ran a shadow
    /// pass for a light the game had explicitly marked as casting none.
    pub casts_shadows: bool,
}

pub struct SkinnedRenderState {
    pub transform: Transform,
    pub joint_matrices: Vec<[[f32; 4]; 4]>,
    pub model: &'static str,
    /// World-space bounding sphere for the frustum test. A radius of zero
    /// means the host did not supply one, and the actor is never culled.
    pub bounds_centre: [f32; 3],
    pub bounds_radius: f32,
    /// The player's own arms, which ride the camera. Held back with the rest
    /// of the weapon layer while a [`ScopeWindow`] is up, so the circle cuts
    /// them rather than a threshold taking them away whole.
    pub viewmodel: bool,
    /// See [`SkinnedActorDraw::wounds`](crate::skinned_actor::SkinnedActorDraw).
    pub wounds: Vec<[f32; 4]>,
}

impl Default for CameraSnapshot {
    fn default() -> Self {
        Self {
            eye: [0.0, 0.0, 0.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            yaw: 0.0,
            pitch: 0.0,
            fov: std::f32::consts::FRAC_PI_4,
            ads_blend: 0.0,
            wall_raise: 0.0,
        }
    }
}
