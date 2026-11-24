// Pose a Spine skeleton with the official runtime and write out where every drawn attachment sits.
//
//   npm install @esotericsoftware/spine-core@4.2      (once; match your Spine editor's version)
//   node tools/spine_pose.js <skeleton.json> <skeleton.atlas> <out.json> [skin[,skin...]]
//
// The skeleton is put in its setup pose with the given skins (default: "default") and its
// constraints applied, exactly as the Spine editor shows it. For each slot that draws something,
// out.json holds the attachment's vertices in world space, the matching points in the part's own
// image (0..1, origin top-left, of the image as it was before the atlas trimmed it) and the mesh
// triangles; plus every bone's world position. tools/gt_from_spine.py turns that into ground truth.
//
// The Spine Runtimes are licensed software: using them needs a Spine editor licence
// (https://esotericsoftware.com/spine-runtimes-license). This script only reads a rig you exported
// yourself; nothing of the runtime is bundled with this repository.
const fs = require('fs');
const spine = require('@esotericsoftware/spine-core');
const [jsonPath, atlasPath, outPath, skinsArg] = process.argv.slice(2);
if (!jsonPath || !atlasPath || !outPath) {
  console.error('usage: node spine_pose.js <skeleton.json> <skeleton.atlas> <out.json> [skin[,skin...]]');
  process.exit(2);
}

class SizeOnlyTexture extends spine.Texture {      // the atlas pages are never drawn here
  constructor(w, h) { super({ width: w, height: h }); }
  setFilters() {} setWraps() {} dispose() {}
}
const atlas = new spine.TextureAtlas(fs.readFileSync(atlasPath, 'utf8'));
for (const page of atlas.pages) page.setTexture(new SizeOnlyTexture(page.width, page.height));
const raw = JSON.parse(fs.readFileSync(jsonPath, 'utf8'));
delete raw.animations;                              // only the setup pose is needed; they can be 50 MB
const data = new spine.SkeletonJson(new spine.AtlasAttachmentLoader(atlas)).readSkeletonData(raw);
const skeleton = new spine.Skeleton(data);
const skin = new spine.Skin('posed');
for (const name of (skinsArg || 'default').split(',')) {
  const s = data.findSkin(name.trim());
  if (!s) { console.error('no skin named "' + name + '"; the rig has: ' + data.skins.map(k => k.name).join(', ')); process.exit(1); }
  skin.addSkin(s);
}
skeleton.setSkin(skin);
skeleton.setToSetupPose();
skeleton.updateWorldTransform(spine.Physics.pose);

const out = { spine: data.version, skins: (skinsArg || 'default').split(',').map(s => s.trim()),
              skeleton: { x: data.x, y: data.y, width: data.width, height: data.height }, bones: [], slots: [] };
for (const b of skeleton.bones)
  out.bones.push({ name: b.data.name, parent: b.parent ? b.parent.data.name : null, x: b.worldX, y: b.worldY,
                   a: b.a, b: b.b, c: b.c, d: b.d, length: b.data.length });
skeleton.drawOrder.forEach((slot, order) => {
  const att = slot.getAttachment();
  if (!att) return;
  const rec = { order, slot: slot.data.name, bone: slot.bone.data.name, name: att.name, alpha: slot.color.a,
                blend: slot.data.blendMode };
  if (att instanceof spine.RegionAttachment) {
    const w = new Array(8);
    att.computeWorldVertices(slot, w, 0, 2);
    // the four corners (bottom-left, top-left, top-right, bottom-right) are those of the packed,
    // trimmed region; say where they are in the image as it was before trimming
    const r = att.region, W = r.originalWidth, H = r.originalHeight;
    const x0 = r.offsetX / W, x1 = (r.offsetX + r.width) / W;
    const yb = (H - r.offsetY) / H, yt = (H - r.offsetY - r.height) / H;
    Object.assign(rec, { type: 'region', path: att.path || att.name, world: w, image: [x0, yb, x0, yt, x1, yt, x1, yb],
                         triangles: [0, 1, 2, 2, 3, 0], size: [W, H] });
  } else if (att instanceof spine.MeshAttachment) {
    const n = att.worldVerticesLength, w = new Array(n);
    att.computeWorldVertices(slot, 0, n, w, 0, 2);
    const r = att.region;
    Object.assign(rec, { type: 'mesh', path: att.path || att.name, world: w, image: Array.from(att.regionUVs),
                         triangles: Array.from(att.triangles), size: [r.originalWidth, r.originalHeight] });
  } else {
    return;                                         // paths, clipping, bounding boxes draw nothing
  }
  out.slots.push(rec);
});
fs.writeFileSync(outPath, JSON.stringify(out));
console.log(out.slots.length + ' drawn slots, ' + out.bones.length + ' bones -> ' + outPath);
