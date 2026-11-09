# metal_renderer

A hand-written Metal renderer for iOS, driven by plain Bevy data.

It knows nothing about any particular game. A host builds a `RenderSnapshot`
from its own ECS world each frame and hands it over:

```rust
let snapshot = my_extractor(app.world_mut(), |id| renderer.has_uploaded_mesh(id));
renderer.render_frame(snapshot);
```

Splitting update, extraction and encoding across three host-visible calls is
deliberate: it is what lets a host time each phase separately.

## Used by

- `bevy_fps_demo` — the game, via `crates/client/src/cadisplaylink/`
- `desert_rust_bevy` — a minimal Bevy app over this renderer
- `desert_rust_metal` — the same map with no engine at all, the control case

Those two are measured against `desert_swift_metal` (Swift + Metal, no engine),
which is the floor. Naming is language + what sits above Metal.

## Decisions that exist for performance reasons

These all look like they could be simplified. They cannot — each one was
measured, and the write-up in `desert_rust_bevy/README.md` has the numbers.

**Textures carry a mip chain and the sampler uses it.** `upload_texture` builds
the chain on the CPU at load; `MTLTextureDescriptor` defaults to one level and
`MTLSamplerDescriptor` defaults to `NotMipmapped`, so both halves have to be
set or minified fragments read level 0 and miss the texture cache. Leaving
either out cost roughly five times the frame rate on the Desert City map.

**Blending is enabled per pipeline, not globally.** The opaque pipeline has it
off. Switching it on for everything costs a read-modify-write of the tile's
colour buffer on every fragment in the frame, and it is invisible because
opaque textures have alpha = 1.

**There are six scene pipelines, not one**, and an MSAA pair of each. Opaque
with and without shadow sampling; a flat-normal variant of both, chosen per
mesh for anything with no normal map, which skips the whole tangent-space
reconstruction that would arrive back at the geometric normal; a blended
variant with shadows, normal mapping and specular all compiled out; and a
second blended one with normal mapping back, for the few transparent meshes
that do carry a map. A quality setting that only scales a uniform or shrinks a
texture still pays for the fetches and the ALU; removing the work needs a
different compilation.

**The shadow passes draw characters and nothing else.** The map's shadows are
baked, so re-casting static geometry every frame repeated work already in a
texture; what is left is zombies, the player and the weapon, which is the one
kind of shadow a bake cannot hold. Both passes are skipped at quality zero,
and the point-light pass whenever no point light is in range. Shrinking the
maps saves little — the cost is the draw calls.

**The offscreen colour target is opt-in.** It is only worth a full-screen store
plus a full-screen load when the scene renders at a size other than the
drawable's, or when MSAA needs resolving.

**Meshes are drawn indexed.** Expanding the index list into a flat vertex array
runs the vertex shader once per index instead of once per vertex, with nothing
for the post-transform cache to reuse.

## What the lighting does

Not PBR. One Blinn-Phong term with a baked indirect term beside it, and four
things worth knowing before reading the shader:

**Light is multiplied in linear and encoded on the way out.** Textures arrive
as `RGBA8Unorm`, which is linear as far as the sampler is concerned, so a
texel written at 0.5 for mid-grey used to be read as half the light rather
than the 0.21 it stands for. Squared in and `sqrt` out, one multiply and one
root against two transcendentals. Each light term is squared where it stands
rather than the sum at the end: squaring the sum would reproduce the old
picture exactly, and only the overlap between terms is what moving to linear
buys. `NO_LINEAR_LIGHT=1` puts it back.

**Shininess comes from the material's roughness,** through the Beckmann
equivalence `2/a⁴ - 2`, and metallic tints the highlight with the surface's
own colour. A metal keeps some of its diffuse, which is wrong — a metal has
none — because there is no reflection probe for it to mirror instead, and
taking it away outright turns a dark metal black.

**Indirect light is a colour, baked.** The lightmap carries one-bounce
irradiance in RGB and sun visibility in A, so a wall under an arch takes the
colour of whatever is lit opposite it. Anything the bake did not cover falls
back to a flat constant. The bake lives in `mapbake_editor`.

**Surfaces with no normal map get a procedural one.** A tiling noise sampled
on the three world planes and blended by the normal, so it needs no UV, with
the tilt taken from the screen-space gradient of that height. It rides only
the flat-normal pipelines, so a mesh with a real map pays nothing.
`NO_DETAIL_NORMAL=1` builds them without it, which is how its per-pixel cost
gets measured.

## Measurement

`render_frame` returns `FrameTimings`. Two fields matter more than they look:

`drawable_wait_ms` is time blocked in `next_drawable`, so it measures the GPU
and the refresh rate. Folded into an "encode" total it reads exactly like CPU
work, which sent several rounds of investigation after the wrong suspect.

`gpu_total_ms` covers every command buffer the frame submitted, not just the
scene pass. Measuring one buffer makes moving work into another buffer look
like removing it.

