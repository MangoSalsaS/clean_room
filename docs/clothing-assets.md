# Clothing asset catalog

This is a rendering catalog, not a simulation-contract change. Ground truth still sorts by
**category** (`headwear` | `innerwear` | `tops` | `bottoms`). Variant and color are appearance
fields so a visual policy can tell items apart from the robot camera.

Default episodes still spawn eight garments (two per category). Those eight are sampled from this
catalog; the catalog is the full set of legal looks.

**Catalog size:** 4 categories × 6 variants × 10 colors = **240** legal appearances. That does not
mean 240 unique meshes. It means **24 primitive recipes** plus a **shared 10-color palette**.

Open [`clothing-assets.html`](clothing-assets.html) in a browser to see every silhouette in a
shared gray fill (shape only). Needs a network connection once to load Three.js from a CDN.

## Why the current look is hard to read

Today (`src/scene/garments.ts` + `VARIANT_COLORS` in `src/sim/state.ts`):

- Several variants are almost the same box (`underwear`, `undershirt`, `blouse`).
- Color is locked to variant/category (yellow headwear, lavender innerwear, teal tops, coral
  bottoms). A policy can “cheat” by hue instead of recognizing clothes.
- Items are ~12–18 cm across. The robot camera sits at ~0.65 m with ~92° FoV and a slight downward
  pitch in the room, and a raised ~1.6 m inspection pose when standing on a dresser access tile
  facing the cabinet. That is enough pixels **if** the silhouette is chunky and the hue is far from
  floor/wood.
- Open-drawer contents are colored folded blocks with **no silhouette**. Wrong-sort recovery from
  RGB currently has almost no shape cue.

The goal is toy-legible, not photoreal: high-contrast, oversized silhouettes that survive JPEG
capture (`image/jpeg` quality 0.9).

## Visual identity rules

Three independent cues, each doing one job:

| Cue | Encodes | Rule |
|---|---|---|
| **Silhouette** | variant (and therefore category family) | Unique outline at ~16–24 px object height. No two variants share the same blob. |
| **Fill color** | instance / variety | One of the 10 catalog colors. Never used as the only category signal. |
| **Category mark** | drawer family | A small, always-visible accent that is the same for every item in a category, independent of fill. |

Category marks (keep these even when fill color randomizes):

| Category | Mark | Primitive |
|---|---|---|
| `headwear` | round badge on top | small sphere / disk, unshaded cream `#f4efe6` |
| `innerwear` | two thin straps or a V-notch | two 2 cm bars or a triangular cutout |
| `tops` | short sleeves or a collar bar | T-arms or a 1 cm collar slab |
| `bottoms` | split legs or a flared hem | two parallel volumes, or a cone for skirts |

Do **not** paint category with the old yellow/lavender/teal/coral fills. Those hues collide with
the 10-color instance palette.

Scale target: longest plan-view dimension **0.22–0.28 m** (about half a cell). Current meshes are
too small. Keep height low (~0.04–0.08 m) so they still read as floor clutter, not furniture.

## Shared color palette (10)

Named ids are what `appearance.colorId` should become in code. Hex is the fill. Colors are spaced
for hue **and** value so two items of the same variant stay separable, and none match the beige
floor (`#c4b8a5`), cream walls, wood dresser, robot cyan (`#4cc9f0`), or robot magenta (`#f72585`).

| `colorId` | Name | Hex | Notes |
|---|---|---|---|
| `crimson` | Crimson | `#c1121f` | High chroma; avoid pairing with wood in the same cell if possible |
| `tangerine` | Tangerine | `#f77f00` | Strong vs floor |
| `lemon` | Lemon | `#ffe94a` | Dark outline or category mark required; pale yellow washes out |
| `lime` | Lime | `#5cb82e` | Distinct from dresser-access green overlay |
| `cobalt` | Cobalt | `#1d4ed8` | Distinct from navy blanket `#3d5a80` |
| `violet` | Violet | `#7b2cbf` | Replaces old innerwear lavender as *fill* |
| `white` | White | `#f5f1ea` | Dark category mark / edge required |
| `charcoal` | Charcoal | `#2b2d31` | Light category mark required |
| `brown` | Cocoa | `#6f4e37` | Risky vs dresser; keep silhouette sharp |
| `aqua` | Aqua | `#0d9488` | Teal-family but darker than robot body |

**Forbidden as garment fills:** robot cyan/magenta, floor beige, wall cream, access-zone green.

Optional but recommended for JPEG and white/charcoal items: a 1–2 px equivalent dark rim
(`MeshBasicMaterial` slightly larger clone, or unlit edge). Do not rely on shadows alone.

## Catalog — one table per category

Variant ids are snake_case strings for `GarmentState.variant`. Silhouettes are Three.js primitives
only (same approach as the current builder). No GLTF for this slice.

### Headwear → drawer `top_left`

| `variant` | Item | Silhouette recipe | Distinguishing cue from robot view |
|---|---|---|---|
| `cap` | Baseball cap | Cylinder crown (r 0.09, h 0.07) + forward box brim | Asymmetric brim; cream disk on crown |
| `beanie` | Beanie | Hemisphere (r 0.10) + tiny pom sphere | Round blob, no brim |
| `brim_hat` | Wide-brim hat | Thin large disk (r 0.14) + short cylinder crown | Biggest circular footprint in the catalog |
| `scarf` | Scarf | Torus loop + one trailing box “tail” | Hole in the middle; tail breaks the circle |
| `visor` | Sun visor | Brim box + open ring (torus, no crown fill) | Empty center; brim only |
| `earflap_hat` | Earflap hat | Hemisphere + two side boxes hanging down | Two “ears”; unique among headwear |

### Innerwear → drawer `top_right`

This category is the current weak spot. Every item must keep a **V-notch or twin straps** plus a
shape that is not a plain box.

| `variant` | Item | Silhouette recipe | Distinguishing cue from robot view |
|---|---|---|---|
| `briefs` | Briefs | Trapezoid body + U-shaped front notch (two boxes + gap) | Smallest garment; U hole |
| `boxers` | Boxers | Short two-leg pair (each 0.07 × 0.04 × 0.10) + waist band | Mini-shorts; twin straps on waist |
| `undershirt` | Sleeveless undershirt | Torso box + two thin shoulder straps, **no sleeves** | Vertical straps; no T-arms |
| `camisole` | Camisole | Narrower torso + two long thin strap lines | Longer straps than undershirt; slimmer body |
| `socks` | Pair of socks | Two separate L-shaped volumes, 4 cm apart | Two small islands, unique in the whole catalog |
| `long_underwear` | Long underwear | Thin long two-leg (length 0.22) + V-notch waist | Long like pants but **narrower** and strapped |

### Tops → drawer `middle`

All tops keep a **collar bar or short sleeves**. That is the category mark.

| `variant` | Item | Silhouette recipe | Distinguishing cue from robot view |
|---|---|---|---|
| `tshirt` | T-shirt | Torso box + two short side sleeves | Classic T |
| `longsleeve` | Long-sleeve shirt | Torso + two long thin sleeves (0.14 each) | Widest left–right span |
| `polo` | Polo | T-shirt + small collar V (two angled boxes) | Collar notch on a T |
| `hoodie` | Hoodie | Torso + short sleeves + rear hood torus/sphere | Lump at the “head” end |
| `tank` | Tank top | Torso + armholes (inset side cuts) + collar bar, **no sleeves** | Sleeveless but **collar bar** (unlike undershirt straps) |
| `sweater` | Crew sweater | Thicker torso (taller Y) + short stubby sleeves | Bulkier than t-shirt; no hood, no collar V |

### Bottoms → drawer `bottom`

Category mark is a **crotch split** or a **flared hem**. Never a single undivided rectangle unless
it is the skirt cone.

| `variant` | Item | Silhouette recipe | Distinguishing cue from robot view |
|---|---|---|---|
| `pants` | Trousers | Two long legs plus a connecting yoke at the waist | Long split, joined at the top |
| `shorts` | Shorts | Same as pants but length 0.10, with a waist yoke | Short split, joined at the top |
| `jeans` | Jeans | Pants + thicker waist band + small back-pocket square | Pocket square; heavier waist |
| `skirt` | Skirt | Cone or trapezoid, **no leg split** | Only unsplit bottom; triangular plan |
| `sweatpants` | Sweatpants | Wider long legs (0.07) + waist yoke + cinched ankle taper | Baggy vs `pants` |
| `cargo_shorts` | Cargo shorts | Shorts + waist yoke + one box “pocket” per side | Side lumps; short length |

## Sampling (when this becomes code)

Suggested spawn policy, compatible with the current reducer:

1. Keep eight episode slots, two per category (unchanged task).
2. For each slot, pick a variant uniformly from that category’s six ids.
3. Pick a color uniformly from the ten ids. Allow duplicate colors across different garments;
   forbid two garments with the **same variant and same color** in one episode so RGB identity is
   unique.
4. Keep `rotationQuarterTurns` as today.
5. `GARMENT_TEMPLATES` becomes a generated list per seed, or a pool + sampler. Stable ids can stay
   `headwear_0`, `headwear_1`, …; variant/color live on the garment record.

Combinatorics for an episode: two headwear variants (with replacement under the uniqueness rule),
etc. The 240 number is the **asset space**, not the number of meshes in the room.

## Rendering notes that matter for the robot feed

- **Floor / bed / couch:** use the full silhouette mesh. Do not switch to a folded square until
  the item is in a drawer.
- **Held (overview):** keep the silhouette on the tray.
- **Held (robot view):** first-person layer at the bottom of the frame should show the **same
  silhouette**, scaled ~1.4×, so pickup confirmation is easy.
- **Open drawer stack:** do **not** collapse to identical slabs. Use a flattened copy of the same
  recipe (scale Y to ~0.4) so a misplaced jeans-in-headwear drawer is still jeans-shaped.
- **Bindings:** today’s loop paints every child mesh the fill color. Category-mark meshes must use
  a **named material** that the color pass skips (`userData.keepColor = true`).
- **No textures required.** Primitive groups plus two materials (fill + mark) are enough. A later
  stripe or polka texture is optional and not needed for 24-way shape ID.

## Is turning this into code realistic?

**Yes.** This is a data table plus about two dozen `switch` branches in `buildGarmentMesh`, not a
new asset pipeline.

What is already in place:

- `GarmentState` already has `variant` and `appearance.color`.
- Meshes are built from primitives; adding recipes is the same pattern as `cap` / `tshirt` /
  `pants`.
- Episode logic does not care which variant is spawned, only `category` and location.
- Tests key off ids and categories, not mesh topology.

What is modest work (half a day to two days, not a new renderer):

- 24 recipes with the scale/mark rules above.
- A 10-color table and a seed-time sampler.
- Binding change so category-mark materials are not recolored.
- Flattened drawer instances instead of generic `BoxGeometry` stacks.
- Slight camera-facing scale bump; maybe a dark rim on `white` / `lemon` / `charcoal`.

What is **not** needed, and would be the unrealistic path:

- Photoreal cloth, wrinkles, or purchased GLTFs for each of 240 looks.
- Unique geometry per color (color is a material uniform).
- A vision model in-repo to “prove” distinguishability. A cheap check is enough: screenshot the
  robot view of each of the 24 variants in `cobalt` on the floor cell ahead of the robot, and
  confirm a human can name variant + category.

Main product risk is **task design**, not engineering: once fills are random, a policy must use
**shape (and the category mark)** to choose a drawer. That is the point of this catalog. If you
later want an easier curriculum, you can still tint the category mark more strongly, or temporarily
constrain colors per category, without throwing away the 24 meshes.

Secondary risk: `brown` vs dresser and `white` vs mattress. If those fail in captures, drop those
two fills or always add the dark rim; do not add textures first.

## Code shape

```text
src/sim/clothingCatalog.ts   # 24 variants, 10 colors, episode sampler
src/scene/garments.ts        # buildGarmentMesh(variant, colorId)
```

Keep `docs/world-and-rendering.md` as camera/layout/pickup rules. This file owns **which clothes
exist and how they should look**.
