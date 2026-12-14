// The preview's 3D view, drawn with three.js (WebGL): lit glossy cubes, real bloom, fog, the
// level's lightshow on a ring tunnel and lasers, sabers with trails, cut pieces and sparks.
// It reads the page's own state and helpers (look, lightOf, riseK, cutAngle, saberAt, ...), so
// it always shows the same thing as the 2D drawing, which stays on top for the review marks.
// World coordinates are the page's (x right, y up, z away from you); three.js looks down -z,
// so z is flipped on the way in.
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const glCanvas = document.getElementById("gl");
let renderer = null;
try {
  renderer = new THREE.WebGLRenderer({ canvas: glCanvas, antialias: true, powerPreference: "high-performance" });
} catch (e) {
  console.warn("No WebGL here: the preview keeps its 2D drawing.", e);
}

if (renderer) {
  renderer.localClippingEnabled = true;
  renderer.toneMapping = THREE.NeutralToneMapping;          // keeps saturated colours saturated
  renderer.toneMappingExposure = 1.0;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x010206);
  scene.fog = new THREE.FogExp2(0x010206, 0.016);
  const haze = new THREE.Color(), baseBg = new THREE.Color(0x010206);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;   // something for glossy cubes to reflect
  scene.environmentIntensity = 0.14;

  const camera = new THREE.PerspectiveCamera(60, 1, 0.05, 400);
  camera.position.set(0, CAM.y, -CAM.z);
  camera.rotation.x = -CAM.pitch;
  camera.updateMatrixWorld();

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.6, 0.2, 0.97);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  // ---------- helpers ----------
  const col3 = (c, k = 1) => new THREE.Color().setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace).multiplyScalar(k);
  const setCol = (target, c, k = 1) => target.setRGB(c[0] / 255, c[1] / 255, c[2] / 255, THREE.SRGBColorSpace).multiplyScalar(k);
  const V = (x, y, z) => new THREE.Vector3(x, y, -z);
  const m4 = new THREE.Matrix4(), m4b = new THREE.Matrix4(), q = new THREE.Quaternion(), pos = new THREE.Vector3(), scl = new THREE.Vector3();
  const Z = new THREE.Vector3(0, 0, 1), Y = new THREE.Vector3(0, 1, 0), tmp = new THREE.Vector3(), tmpC = new THREE.Color();
  const additive = (o = {}) => new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, ...o });
  function inst(geo, mat, n) { const m = new THREE.InstancedMesh(geo, mat, n); m.frustumCulled = false; m.count = 0; scene.add(m); return m; }
  // an instanced mesh with room for instance i: a fuller stretch than any before gets a bigger one in its place,
  // the ones placed so far kept (until 1.9.1 the pools had a fixed size: bombs past 64, walls past 48, cubes past
  // 320 and chain links past 200 of a colour on screen at once were left out)
  function room(mesh, i) {
    const have = mesh.instanceMatrix.count;
    if (i < have) return mesh;
    const m = new THREE.InstancedMesh(mesh.geometry, mesh.material, Math.max(2 * have, i + 1));
    m.frustumCulled = false; m.count = mesh.count;
    m.instanceMatrix.array.set(mesh.instanceMatrix.array);
    scene.remove(mesh); mesh.dispose(); scene.add(m);
    return m;
  }
  function placeAt(mesh, i, x, y, z, ang, s = 1) {           // our coordinates; ang turns about the view axis
    pos.set(x, y, -z); q.setFromAxisAngle(Z, ang); scl.set(s, s, s);
    mesh.setMatrixAt(i, m4.compose(pos, q, scl));
  }
  function beam(mesh, i, a, b, r) {                         // a cylinder from a to b (our coordinates), radius r
    const pa = V(...a), pb = V(...b), d = tmp.subVectors(pb, pa), len = d.length();
    q.setFromUnitVectors(Y, d.normalize()); pos.addVectors(pa, pb).multiplyScalar(0.5); scl.set(r, len, r);
    mesh.setMatrixAt(i, m4.compose(pos, q, scl));
  }
  function done(...meshes) { for (const m of meshes) { m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true; } }

  // ---------- lights ----------
  scene.add(new THREE.HemisphereLight(0x8a96ad, 0x07080b, 0.35));
  const key = new THREE.DirectionalLight(0xffffff, 1.1);   // a cube's face toward you shows about its own colour
  key.position.set(-2.5, 6, 4); scene.add(key);
  const lampL = new THREE.PointLight(0xff0000, 0, 0, 1.2), lampR = new THREE.PointLight(0x0000ff, 0, 0, 1.2);
  lampL.position.copy(V(-3.5, 3.5, 5)); lampR.position.copy(V(3.5, 3.5, 5)); scene.add(lampL, lampR);

  // ---------- the stage ----------
  // a dark glossy platform (it catches the lights' sheen, it does not mirror the cubes)
  const platform = new THREE.Mesh(new THREE.BoxGeometry(3.0, 0.4, 90),
    new THREE.MeshStandardMaterial({ color: 0x020203, roughness: 0.75, metalness: 0.2 }));
  platform.position.copy(V(0, -0.2, 43.8)); scene.add(platform);
  const stripMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  for (const x of [-1.47, 1.47]) {
    const s = new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.03, 90), stripMat);
    s.position.copy(V(x, 0.01, 43.8)); scene.add(s);
  }
  const front = new THREE.Mesh(new THREE.BoxGeometry(2.98, 0.03, 0.035), stripMat);   // the platform's glowing front edge
  front.position.copy(V(0, 0.01, -1.2)); scene.add(front);
  const stripes = inst(new THREE.BoxGeometry(2.9, 0.004, 0.035), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.05, 0.055, 0.07) }), 40);
  // ---------- the environment: scene families after the game's environments ----------
  // Each map names an environment; environments that look alike share a family (the shapes are our
  // own, after how the game's look: square or triangle frame tunnels, crossing lasers, spiral stairs,
  // ray fans, open sky, a concert stage). All are drawn from the same pools: dark structure blocks,
  // lit strips, lasers and soft clouds. The light groups light them: 0 the back lasers, 1 the
  // structure's own lights ("rings"), 2/3 the left and right lasers, 4 the centre lights; ring spin
  // (8) and zoom (9) move the structure.
  const FAMILY_OF = {};
  for (const [fam, names] of Object.entries({
    square: "Default Nice CrabRave Monstercat Monstercat2 KDA Timbaland Tutorial Multiplayer Dragons Dragons2 Collider",
    triangle: "Triangle Prism Kaleidoscope",
    mirror: "BigMirror Origins TheSecond Lattice Grid TheRollingStones LinkinPark LinkinPark2 Skrillex Interscope Rocket",
    spiral: "Panic Panic2",
    rays: "FitBeat EDM Lizzo GreenDay GreenDayGrenade Coldplay",
    sky: "BTS Billie GlassDesert TheWeeknd",
    spooky: "Halloween Halloween2 Halloween2026",
    stage: "Gaga Metallica Queen Britney HipHop HipHopMixtape2 Prodigy Pyro RockMixtape RockMixtape2 DaftPunk Weave",
  })) for (const n of names.split(" ")) FAMILY_OF[n.toLowerCase()] = fam;
  const envKey = name => String(name || "").replace(/Environment$/i, "").toLowerCase();
  const familyOf = name => FAMILY_OF[envKey(name)] || "square";      // unknown ones: The First's family
  const CROSSED = new Set(["nice", "crabrave", "monstercat", "monstercat2"]);   // square frames with crossing lasers
  // how each family's air looks: background, fog density, the end glow's strength
  // (the game's air is nearly black: lights tint it only a little)
  const AIR = { square: [0x000102, 0.016, 0.8, 0.010], triangle: [0x000102, 0.015, 0.9, 0.010], mirror: [0x010203, 0.013, 1.1, 0.013],
    spiral: [0x010102, 0.014, 0.9, 0.011], rays: [0x000102, 0.014, 1.0, 0.010], sky: [0x05060a, 0.010, 1.3, 0.022],
    spooky: [0x020304, 0.016, 0.9, 0.006], stage: [0x000102, 0.015, 0.8, 0.010] };

  const POOL = 1400;
  const blocks = inst(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x06070a, roughness: 0.7, metalness: 0.3 }), POOL);
  const strips = inst(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial({ color: 0xffffff }), POOL);
  strips.setColorAt(0, tmpC.setRGB(0, 0, 0));
  const MAXL = 120;
  const lasers = inst(new THREE.CylinderGeometry(1, 1, 1, 8, 1, true), additive({ fog: false }), MAXL);
  lasers.setColorAt(0, tmpC.setRGB(0, 0, 0));
  const laserGlow = inst(new THREE.CylinderGeometry(1, 1, 1, 12, 1, true), additive({ fog: false, opacity: 0.5 }), MAXL);
  laserGlow.setColorAt(0, tmpC.setRGB(0, 0, 0));
  let nBlk = 0, nStr = 0, nLas = 0;
  function block(x, y, z, sx, sy, sz, ang = 0) {          // a dark structure block (our coordinates), turned about the view axis
    if (nBlk >= POOL) return;
    pos.copy(V(x, y, z)); q.setFromAxisAngle(Z, ang); scl.set(sx, sy, sz);
    blocks.setMatrixAt(nBlk++, m4.compose(pos, q, scl));
  }
  function strip(x, y, z, sx, sy, sz, ang, c3) {          // a lit strip
    if (nStr >= POOL) return;
    pos.copy(V(x, y, z)); q.setFromAxisAngle(Z, ang); scl.set(sx, sy, sz);
    strips.setMatrixAt(nStr, m4.compose(pos, q, scl)); strips.setColorAt(nStr++, c3);
  }
  function laser(a, b, r, c3) {                           // a bright core in a wide soft glow
    if (nLas >= MAXL) return;
    const i = nLas++;
    beam(lasers, i, a, b, r); lasers.setColorAt(i, c3);
    beam(laserGlow, i, a, b, r * 3.5); laserGlow.setColorAt(i, tmpC.copy(c3).multiplyScalar(0.07));
  }
  // soft clouds (the sky family)
  const cloudMat = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.55, depthWrite: false });
  const clouds = inst(new THREE.PlaneGeometry(1, 1), cloudMat, 90);
  const CLOUDS = Array.from({ length: 90 }, (_, i) => {
    let s = i * 4111 + 7;
    const r = () => (s = s * 16807 % 2147483647) / 2147483647, side = i % 2 ? 1 : -1;
    return [side * (2.2 + r() * 40), -3.5 + r() * 3, 8 + r() * 140, 8 + r() * 18];
  });
  // bare trees (the spooky family): each a trunk and two levels of crooked branches, as [x, y, length, angle, thickness]
  const TREES = [];
  {
    let s = 991;
    const r = () => (s = s * 16807 % 2147483647) / 2147483647;
    for (let i = 0; i < 14; i++) {
      const side = i % 2 ? 1 : -1, x = side * (4.5 + r() * 4), z = 12 + i * 4.2 + r() * 2, parts = [];
      const grow = (x0, y0, len, ang, th, depth) => {
        parts.push([x0 + Math.cos(ang) * len / 2, y0 + Math.sin(ang) * len / 2, len, ang, th]);
        if (!depth) return;
        const x1 = x0 + Math.cos(ang) * len, y1 = y0 + Math.sin(ang) * len, k = depth === 2 ? 3 : 2;
        for (let b = 0; b < k; b++) grow(x1, y1, len * (0.55 + r() * 0.25), ang + (b - (k - 1) / 2) * 0.7 + (r() - 0.5) * 0.5, th * 0.6, depth - 1);
      };
      grow(x, -2, 5 + r() * 3, Math.PI / 2 - side * (0.1 + r() * 0.15), 0.45, 2);
      TREES.push({ z, parts });
    }
  }
  // the glow at the end of the tunnel
  const glowTex = (() => {
    const c = document.createElement("canvas"); c.width = c.height = 128;
    const g = c.getContext("2d"), r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    r.addColorStop(0, "rgba(255,255,255,1)"); r.addColorStop(0.25, "rgba(255,255,255,0.35)"); r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
  })();
  const endGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTex, blending: THREE.AdditiveBlending, depthWrite: false, fog: false, transparent: true }));
  endGlow.position.copy(V(0, 1.7, 160)); endGlow.scale.set(80, 52, 1);   // only the far end glows
  scene.add(endGlow);                       // (until 1.9.1 this sat inside the comment above: the glow never showed)
  cloudMat.map = glowTex;
  // dust
  const dustGeo = new THREE.BufferGeometry();
  dustGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(DUST.length * 3), 3));
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ size: 0.035, transparent: true, opacity: 0.8, blending: THREE.AdditiveBlending, depthWrite: false }));
  dust.frustumCulled = false; scene.add(dust);

  // ---------- cubes, arrows, bombs, chains ----------
  const h = CUBE / 2, MAXN = 320;
  const cubeGeo = new RoundedBoxGeometry(CUBE, CUBE, CUBE, 4, 0.075);
  const cubeMat = () => new THREE.MeshPhysicalMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.05, clearcoat: 0.45,
    clearcoatRoughness: 0.2, emissive: 0xffffff, emissiveIntensity: 0.16 });
  const cubes = [inst(cubeGeo, cubeMat(), MAXN), inst(cubeGeo, cubeMat(), MAXN)];
  // a soft glow around each cube, as in the game: a slightly larger shell seen from inside, added to the light
  const haloMat = () => new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.BackSide, transparent: true, opacity: 0.05,
    blending: THREE.AdditiveBlending, depthWrite: false });
  const halos = [inst(cubeGeo, haloMat(), MAXN), inst(cubeGeo, haloMat(), MAXN)];
  // the face toward you is lighter inside a darker bevel, as on the game's cubes
  const faceShape = (() => { const s = new THREE.Shape(), r = 0.05, a = CUBE * 0.39;
    s.moveTo(-a + r, -a); s.lineTo(a - r, -a); s.quadraticCurveTo(a, -a, a, -a + r); s.lineTo(a, a - r); s.quadraticCurveTo(a, a, a - r, a);
    s.lineTo(-a + r, a); s.quadraticCurveTo(-a, a, -a, a - r); s.lineTo(-a, -a + r); s.quadraticCurveTo(-a, -a, -a + r, -a); return s; })();
  const faceGeo = new THREE.ShapeGeometry(faceShape, 4).translate(0, 0, h + 0.002);
  const faceMat = () => new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.35, metalness: 0.05, emissive: 0xffffff, emissiveIntensity: 0.24 });
  const faces = [inst(faceGeo, faceMat(), MAXN), inst(faceGeo, faceMat(), MAXN)];
  // the arrow: a flat chevron on the face toward you, at the edge the saber comes in from
  const arrowGeo = new THREE.ShapeGeometry(new THREE.Shape([new THREE.Vector2(-0.62 * h, 0.66 * h), new THREE.Vector2(0, 0.28 * h), new THREE.Vector2(0.62 * h, 0.66 * h)]));
  arrowGeo.translate(0, 0, h + 0.004);
  const arrowMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.1, 1.1, 1.1), side: THREE.DoubleSide });   // bright, with only a little glow
  let arrows = inst(arrowGeo, arrowMat, MAXN * 2);
  let dots = inst(new THREE.CircleGeometry(0.068, 24).translate(0, 0, h + 0.004), arrowMat, MAXN);
  const linkGeo = new RoundedBoxGeometry(CUBE, 0.11, 0.3, 2, 0.03);
  const links = [inst(linkGeo, cubeMat(), 200), inst(linkGeo, cubeMat(), 200)];
  // bombs: dark glossy metal balls with spikes, as in the game, where they are seen by what they reflect and by
  // their outline against the lit scene; here a rim of the scene's light (rimCol, set every frame) and their own
  // reflections keep them clear against the dark air
  const bombEnv = pmrem.fromScene(new RoomEnvironment(), 0.02).texture;
  const bombMat = new THREE.MeshStandardMaterial({ color: 0x1a1b21, roughness: 0.32, metalness: 0.8, envMap: bombEnv, envMapIntensity: 1.5 });
  const rimCol = new THREE.Color(0.35, 0.36, 0.42);
  bombMat.onBeforeCompile = sh => {
    sh.uniforms.rimCol = { value: rimCol };
    sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nuniform vec3 rimCol;")
      .replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n" +
        "{ float f = 1.0 - abs(dot(normal, normalize(vViewPosition))); totalEmissiveRadiance += rimCol * (0.12 + pow(f, 2.2)); }");
  };
  let bombs = inst(new THREE.IcosahedronGeometry(0.19, 2), bombMat, 64);
  let spikes = inst(new THREE.ConeGeometry(0.045, 0.17, 8).translate(0, 0.22, 0), bombMat, 64 * 6);
  const SPIKE_Q = [[0, 0, 0], [Math.PI, 0, 0], [0, 0, Math.PI / 2], [0, 0, -Math.PI / 2], [Math.PI / 2, 0, 0], [-Math.PI / 2, 0, 0]]
    .map(e => new THREE.Quaternion().setFromEuler(new THREE.Euler(...e)));

  // ---------- walls: as in the game, a frame of white-hot edges glowing in the wall's colour, and crackling lines of
  // light across faces you see through ----------
  const MAXW = 48;
  // the crackle: jagged lines of light on a faint fill, drawn once; laid on each face in metres (vMapUv below), so a
  // long wall gets more of it, not a stretched copy
  const crackTex = (() => {
    const N = 256, cv = document.createElement("canvas"); cv.width = cv.height = N;
    const g = cv.getContext("2d");
    g.fillStyle = "rgba(255,255,255,0.035)"; g.fillRect(0, 0, N, N);
    let seed = 7;
    const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
    g.lineCap = g.lineJoin = "round";
    for (let k = 0; k < 9; k++) {                            // each line wanders across the tile and wraps round its edges
      let x = rnd() * N, y = rnd() * N, a = rnd() * Math.PI * 2;
      const pts = [[x, y]];
      for (let j = 0; j < 14; j++) { a += (rnd() - 0.5) * 1.6; x += Math.cos(a) * 14; y += Math.sin(a) * 14; pts.push([x, y]); }
      for (const [w, al] of [[4, 0.12], [1.3, 0.85]])       // a soft glow, then the bright line
        for (const ox of [-N, 0, N]) for (const oy of [-N, 0, N]) {
          g.strokeStyle = `rgba(255,255,255,${al})`; g.lineWidth = w; g.beginPath();
          pts.forEach(([px, py], i) => (i ? g.lineTo(px + ox, py + oy) : g.moveTo(px + ox, py + oy))); g.stroke();
        }
    }
    const tx = new THREE.CanvasTexture(cv); tx.wrapS = tx.wrapT = THREE.RepeatWrapping; tx.colorSpace = THREE.SRGBColorSpace;
    return tx;
  })();
  const wallMat = new THREE.MeshBasicMaterial({ color: 0xffffff, map: crackTex, transparent: true, blending: THREE.AdditiveBlending,
    depthWrite: false, side: THREE.DoubleSide });
  wallMat.onBeforeCompile = sh => {                          // the face's size in metres, from the instance's scale
    sh.vertexShader = sh.vertexShader.replace("#include <uv_vertex>", "#include <uv_vertex>\n" +
      "#ifdef USE_INSTANCING\n" +
      "{ vec3 sc = vec3(length(instanceMatrix[0].xyz), length(instanceMatrix[1].xyz), length(instanceMatrix[2].xyz));\n" +
      "  vec3 an = abs(normal); vec2 s2 = an.x > 0.5 ? sc.zy : (an.y > 0.5 ? sc.xz : sc.xy);\n" +
      "  vMapUv = uv * s2 / 1.4 + vec2(instanceMatrix[3].x * 0.37, instanceMatrix[3].z * 0.11); }\n" +
      "#endif");
  };
  let walls = inst(new THREE.BoxGeometry(1, 1, 1), wallMat, MAXW);
  const edgeMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  let edges = inst(new THREE.BoxGeometry(1, 1, 1), edgeMat, MAXW * 12);
  const glowMat = additive({ opacity: 0.2 });                // a soft halo round each edge, beside the bloom
  let glows = inst(new THREE.BoxGeometry(1, 1, 1), glowMat, MAXW * 12);

  // ---------- arcs: glowing tubes, built once per arc ----------
  // arcs end just behind the cutting plane (an arc whose head has passed would otherwise run past the camera)
  const nearClip = [new THREE.Plane(new THREE.Vector3(0, 0, -1), 0.3)];
  const arcMats = [additive({ opacity: 0.55, clippingPlanes: nearClip }), additive({ opacity: 0.55, clippingPlanes: nearClip })];
  const arcCache = new Map();
  function arcMesh(a, M) {
    const k = a, have = arcCache.get(k);
    if (have && have.njs === M) return have.mesh;
    if (have) { scene.remove(have.mesh); have.mesh.geometry.dispose(); }
    const hx = laneX(a.x), hy = rowY(a.y), tx = laneX(a.tx), ty = rowY(a.ty);
    const dh = DIR_VEC[a.d] || [0, 0], dt = DIR_VEC[a.tc] || [0, 0], L = 1.3;
    const c1x = hx + dh[0] * a.mu * L, c1y = hy + dh[1] * a.mu * L, c2x = tx - dt[0] * a.tmu * L, c2y = ty - dt[1] * a.tmu * L;
    const pts = [];
    for (let i = 0; i <= 40; i++) {
      const u = i / 40;
      pts.push(V(bez(hx, c1x, c2x, tx, u), Math.max(0.05, bez(hy, c1y, c2y, ty, u)), M.z(a.t + (a.tt - a.t) * u, a.t)));
    }
    const mesh = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 80, 0.022, 8), arcMats[a.c] || arcMats[0]);
    mesh.frustumCulled = false; scene.add(mesh);
    arcCache.set(k, { mesh, njs: M });
    return mesh;
  }

  // ---------- sabers ----------
  function makeSaber() {
    const g = new THREE.Group();
    const core = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 16, 1), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.9, 1.9, 1.9) }));
    const shell = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 16, 1), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9 }));
    const tip = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshBasicMaterial({ color: new THREE.Color(1.6, 1.6, 1.6) }));
    const hilt = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 16, 1), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.3, metalness: 0.8 }));
    const cap = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 16), new THREE.MeshStandardMaterial({ color: 0x1a1c22, roughness: 0.4, metalness: 0.8 }));
    g.add(core, shell, tip, hilt, cap); scene.add(g);
    const tg = new THREE.BufferGeometry(), K = 16;
    tg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(K * 2 * 3), 3));
    tg.setAttribute("color", new THREE.BufferAttribute(new Float32Array(K * 2 * 3), 3));
    const idx = [];
    for (let i = 0; i < K - 1; i++) { const a = i * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    tg.setIndex(idx);
    const trail = new THREE.Mesh(tg, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide }));
    trail.frustumCulled = false; scene.add(trail);
    return { g, core, shell, tip, hilt, cap, trail, K };
  }
  const sabers = [makeSaber(), makeSaber()];
  function orient(mesh, a, b, r) {                          // a cylinder mesh from a to b (three coordinates)
    const d = tmp.subVectors(b, a), len = d.length();
    mesh.quaternion.setFromUnitVectors(Y, d.normalize()); mesh.position.addVectors(a, b).multiplyScalar(0.5); mesh.scale.set(r, len, r);
  }
  function updateSaber(S3, cuts, c, t, col) {
    const S = saberAt(cuts, c, t);
    S3.g.visible = S3.trail.visible = !!S;
    if (!S) return;
    const a = V(...S.base), b = V(...S.end), p0 = V(...S.pommel), hd = V(...S.hand);
    orient(S3.core, a, b, 0.011); orient(S3.shell, a, b, 0.021);
    S3.shell.material.color.copy(col).multiplyScalar(1.5);
    S3.tip.position.copy(b); S3.tip.scale.setScalar(0.022);
    orient(S3.hilt, p0, hd, 0.03); S3.hilt.material.color.copy(col).multiplyScalar(0.25);
    S3.cap.position.copy(p0); S3.cap.quaternion.copy(S3.hilt.quaternion); S3.cap.scale.set(0.034, 0.03, 0.034);
    const P = S3.trail.geometry.attributes.position, C = S3.trail.geometry.attributes.color;
    for (let i = 0; i < S3.K; i++) {                         // the ribbon: where the blade was over the last ~0.15 s
      const s = saberAt(cuts, c, t - (S3.K - 1 - i) * 0.01) || S, k = i / (S3.K - 1);
      const lo = V(...lerp3(s.base, s.end, 0.5)), hi = V(...s.end);
      P.setXYZ(i * 2, lo.x, lo.y, lo.z); P.setXYZ(i * 2 + 1, hi.x, hi.y, hi.z);
      tmpC.copy(col).lerp(new THREE.Color(1, 1, 1), 0.6 * k ** 3).multiplyScalar(0.7 * k ** 1.6);   // white at the blade, fading into colour
      C.setXYZ(i * 2, tmpC.r * 0.25, tmpC.g * 0.25, tmpC.b * 0.25); C.setXYZ(i * 2 + 1, tmpC.r, tmpC.g, tmpC.b);
    }
    P.needsUpdate = C.needsUpdate = true;
  }

  // ---------- cut pieces and sparks ----------
  const MAXP = 64;
  const halfGeo = [new THREE.BoxGeometry(h, CUBE, CUBE).translate(-h / 2, 0, 0), new THREE.BoxGeometry(h, CUBE, CUBE).translate(h / 2, 0, 0)];
  const pieces = [];
  for (let i = 0; i < MAXP; i++) {
    const body = cubeMat(), cut = new THREE.MeshBasicMaterial({ color: new THREE.Color(2.2, 2.2, 2.2), transparent: true });
    body.transparent = true;
    const m = new THREE.Mesh(halfGeo[0], [cut, body, body, body, body, body]);
    m.userData = { body, cut, left: [cut, body, body, body, body, body], right: [body, cut, body, body, body, body] };
    m.visible = false; m.frustumCulled = false;
    scene.add(m); pieces.push(m);
  }
  const MAXS = 1600, sparkGeo = new THREE.BufferGeometry();
  sparkGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(MAXS * 6), 3));
  sparkGeo.setAttribute("color", new THREE.BufferAttribute(new Float32Array(MAXS * 6), 3));
  const sparks = new THREE.LineSegments(sparkGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false }));
  sparks.frustumCulled = false; scene.add(sparks);

  // ---------- size: the same projection as the page's 2D drawing ----------
  // resolution follows the frame rate: big windows on sharp screens render a little softer instead of stuttering
  let size = "", quality = 1, avg = 16, lastT = 0, frames = 0;
  function pace() {
    const now = performance.now(), dt = lastT ? now - lastT : 16;
    lastT = now;
    if (dt > 100) return;                                    // paused or hidden: no signal
    avg = avg * 0.95 + dt * 0.05;
    if (++frames % 90) return;
    if (avg > 24 && quality > 0.5) quality = Math.max(0.5, quality * 0.8);
    else if (avg < 13 && quality < 1) quality = Math.min(1, quality * 1.15);
  }
  function fit(w, hgt, dpr, F) {
    dpr *= quality;
    const key = `${w}x${hgt}@${dpr}/${F}`;
    if (key === size) return;
    size = key;
    renderer.setPixelRatio(dpr); renderer.setSize(w, hgt, false);
    composer.setPixelRatio(dpr); composer.setSize(w, hgt);
    const n = camera.near;
    camera.projectionMatrix.makePerspective(-w / 2 / F * n, w / 2 / F * n, 0.52 * hgt / F * n, -0.48 * hgt / F * n, n, camera.far);
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  }

  // ---------- one frame ----------
  let lastLevel = null;
  function render(lv, t, w, hgt, dpr, F) {
    pace();
    // the camera is the player's head: it leans and crouches with the page's HEAD (set for this scene)
    camera.position.set(HEAD.x, CAM.y + HEAD.dy, -CAM.z); camera.rotation.set(-CAM.pitch, 0, HEAD.roll); camera.updateMatrixWorld();
    fit(w, hgt, dpr, F);
    // (blocks move as levelMotion says: at the level's NJS, or as its NJS events set it)
    const L = look(lv), M = levelMotion(lv), far = M.far(t), t0 = t - 0.45, t1 = t + M.ahead(t);
    const hand = [col3(L.hands[0]), col3(L.hands[1])];
    if (lastLevel !== lv) {
      lastLevel = lv;
      for (const c of [0, 1]) {
        for (const m of [cubes[c].material, links[c].material]) { m.color.copy(hand[c]); m.emissive.copy(hand[c]); }
        halos[c].material.color.copy(hand[c]).multiplyScalar(0.5);
        faces[c].material.color.copy(hand[c]); faces[c].material.emissive.copy(hand[c]);
        arcMats[c].color.copy(hand[c]).multiplyScalar(1.6);
      }
      // (the wall's colour, kept bright enough to read on any scene: a dark scheme colour keeps its hue)
      const wc = col3(L.walls), lum = 0.2126 * wc.r + 0.7152 * wc.g + 0.0722 * wc.b;
      if (lum < 0.25) wc.multiplyScalar(0.25 / Math.max(lum, 0.01));
      wallMat.color.copy(wc).lerp(new THREE.Color(1, 1, 1), 0.3).multiplyScalar(0.8);
      edgeMat.color.copy(wc).lerp(new THREE.Color(1, 1, 1), 0.5).multiplyScalar(2.0);
      glowMat.color.copy(wc).multiplyScalar(1.0);
      for (const { mesh } of arcCache.values()) { scene.remove(mesh); mesh.geometry.dispose(); }
      arcCache.clear();
    }
    // the lightshow
    const back = lightOf(lv, L, 0, t), ring = lightOf(lv, L, 1, t), left = lightOf(lv, L, 2, t), right = lightOf(lv, L, 3, t), cen = lightOf(lv, L, 4, t);
    setCol(stripMat.color, mix(cen.col, WHITE, 0.35), 0.5 + 0.9 * Math.min(1, cen.br));
    const envName = opts.env || lv.environment, air = AIR[familyOf(envName)];   // opts.env: try another environment
    const amt = Math.min(1, 0.12 + 0.5 * back.br + 0.35 * cen.br);
    setCol(endGlow.material.color, mix(back.col, cen.col, 0.5), 0.35 * amt * air[2]);
    setCol(lampL.color, left.col); lampL.intensity = 6 * Math.min(1.3, left.br);
    setCol(lampR.color, right.col); lampR.intensity = 6 * Math.min(1.3, right.br);
    setCol(dust.material.color, mix(mix(back.col, cen.col, 0.5), WHITE, 0.3), 0.9);
    // the air glows in the lights' colours, as in the game (fog and background)
    haze.setRGB(0, 0, 0);
    for (const [st, w] of [[back, 0.9], [ring, 0.7], [left, 0.5], [right, 0.5], [cen, 0.8]])
      if (st.br > 0.01) haze.add(setCol(tmpC, st.col, w * Math.min(1.2, st.br)));
    haze.multiplyScalar(air[3]);
    baseBg.setHex(air[0]); scene.fog.density = air[1];
    scene.fog.color.copy(haze).add(baseBg); scene.background.copy(haze).multiplyScalar(0.7).add(baseBg);
    // the environment
    const fam = familyOf(envName), key = envKey(envName);
    nBlk = nStr = nLas = 0;
    const lit = (st, k = 1, base = 0) => {                 // a light's colour now; a dim grey when it is off
      const b = Math.min(1.3, st.br);
      return b > 0.02 || base ? setCol(new THREE.Color(), st.col, base + k * b) : new THREE.Color(0.01, 0.011, 0.016);
    };
    const twist = ringTwist(L, t), gap = ringGap(L, t), ringC = lit(ring, 1.15, 0.03), cenC = lit(cen, 1.6, 0.15);
    // frames around the track: dark polygons, lit along their inner edge
    function frames(sides, R, count, z0, dz, twistK, thick, spin0 = 0) {
      const side = 2 * R * Math.sin(Math.PI / sides), ap = R * Math.cos(Math.PI / sides);
      for (let r = 0; r < count; r++) {
        const z = z0 + r * dz * gap, rot = spin0 + twist * (1 + r * 0.1) + r * twistK;
        for (let s = 0; s < sides; s++) {
          const mid = rot + (s + 0.5) * 2 * Math.PI / sides, c = Math.cos(mid), sn = Math.sin(mid);
          block(c * (ap + thick / 2), 1.7 + sn * (ap + thick / 2), z, side + thick, thick, thick * 0.7, mid + Math.PI / 2);
          strip(c * (ap - 0.02), 1.7 + sn * (ap - 0.02), z - thick * 0.36, side * 0.92, 0.04, 0.04, mid + Math.PI / 2, ringC);
        }
      }
    }
    // a dark gate across the track that the cubes come through, its inner edge lit by the centre lights
    function gate(z, w = 2.6, top = 4.2) {
      block(-w, top / 2 - 2, z, 0.3, top + 4, 0.3); block(w, top / 2 - 2, z, 0.3, top + 4, 0.3);
      block(0, top, z, 2 * w + 0.3, 0.3, 0.3); block(0, -0.75, z, 2 * w + 0.3, 0.3, 0.3);
      const c = lit(cen, 1.2, 0.08);
      strip(-w + 0.19, top / 2 - 1, z - 0.18, 0.03, top + 2, 0.03, 0, c); strip(w - 0.19, top / 2 - 1, z - 0.18, 0.03, top + 2, 0.03, 0, c);
      strip(0, top - 0.19, z - 0.18, 2 * w - 0.35, 0.03, 0.03, 0, c);
    }
    // the back lasers: a row of beams standing at the far end
    function backRow() {
      for (let i = 0; i < 5; i++) {
        const x = (i - 2) * 8, a = (i - 2) * 0.24;
        laser([x, -3, 100], [x + Math.sin(a) * 90, 87, 100], 0.09, lit(back, 1.7));
      }
    }
    // the back lasers as two doubled pairs crossing high over the track's end
    function crossed() {
      const c = lit(back, 1.7);
      for (const s of [-1, 1]) for (const d of [0, 0.7]) laser([s * (16 + d), -40, 75], [-s * (16 - d), 60, 75], 0.08, c);
    }
    // the left and right lasers: four on each side, swinging at the map's laser speed
    function sideLasers(x0 = 8, z0 = 16) {
      for (const [side, st, k] of [[-1, left, 12], [1, right, 13]]) {
        const turn = laserTurn(L, k, t), c = lit(st, 1.7);
        for (let j = 0; j < 4; j++) {
          const z = z0 + j * 12, bx = side * (x0 + j * 1.6), lean = -side * (0.15 + 0.4 * (0.5 + 0.5 * Math.sin(turn + j * 0.9)));
          laser([bx, -1, z], [bx + Math.sin(lean) * 70, -1 + Math.cos(lean) * 70, z + 8], 0.035, c);
        }
      }
    }
    if (fam === "square") {
      const heavy = CROSSED.has(key);
      frames(4, heavy ? 9.5 : 8.6, heavy ? 18 : 24, 9, heavy ? 0.95 : 0.7, 0.035, heavy ? 0.8 : 0.55);
      gate(13); sideLasers(); if (heavy) crossed(); else backRow();
    } else if (fam === "triangle") {
      frames(3, 12, 14, 10, 1.3, 0.05, 0.7, -Math.PI / 6);
      gate(13); crossed(); sideLasers();
    } else if (fam === "mirror") {
      // long rails of light along both sides, a gate, and the crossing lasers
      for (const x of [-3.4, -3.2, 3.2, 3.4]) strip(x, -0.4, 70, 0.04, 0.04, 140, 0, ringC);
      for (let j = 0; j < 6; j++) { const z = 14 + j * 16; block(-3.3, -1.4, z, 0.5, 2, 0.5); block(3.3, -1.4, z, 0.5, 2, 0.5); block(0, -0.6, z, 7, 0.4, 0.5); }
      gate(13); crossed(); sideLasers(9, 24);
    } else if (fam === "spiral") {
      // two spiral staircases winding around the track, two tall arched windows at the end
      for (const h of [0, Math.PI]) {
        for (let k = 0; k < 95; k++) {
          const a = h + k * 0.2 + twist, z = 12 + k * 0.95 * gap / 4, R = 7.6, c = Math.cos(a), sn = Math.sin(a);
          block(c * R, 1.7 + sn * R, z, 1.5, 0.28, 1.1, a + Math.PI / 2);
          if (k % 2 === 0) strip(c * (R - 0.16), 1.7 + sn * (R - 0.16), z - 0.4, 1.3, 0.04, 0.04, a + Math.PI / 2, ringC);
        }
      }
      const wc = lit(cen, 1.4, 0.55).lerp(new THREE.Color(1, 1, 1), 0.35);
      for (const x of [-2.4, 2.4]) {
        strip(x, 7.5, 92, 2.6, 8, 0.1, 0, wc);
        strip(x, 11.5, 92, 1.84, 1.84, 0.1, Math.PI / 4, wc);          // the pointed top
        block(x, 8, 91.9, 0.12, 9.5, 0.12); block(x, 7.2, 91.9, 2.6, 0.12, 0.12);   // the window's bars
      }
      sideLasers();
    } else if (fam === "rays") {
      // half rings on both sides, fans of thin rays spreading from them, a sunburst at the end
      for (const side of [-1, 1]) {
        for (let r = 0; r < 4; r++) {
          const z = 18 + r * 3 * gap, cx = side * 10;
          for (let s = 0; s < 9; s++) {
            const a = (side < 0 ? 0 : Math.PI) + (s - 4) * 0.33, c = Math.cos(a), sn = Math.sin(a);
            block(cx + c * 5.6, 1.7 + sn * 5.6, z, 1.9, 0.45, 0.6, a + Math.PI / 2);
            strip(cx + c * 5.3, 1.7 + sn * 5.3, z - 0.32, 1.7, 0.05, 0.05, a + Math.PI / 2, ringC);
          }
        }
        const st = side < 0 ? left : right, turn = laserTurn(L, side < 0 ? 12 : 13, t), c = lit(st, 1.5);
        for (let j = 0; j < 14; j++) {
          const a = 0.12 + j * 0.095 + 0.12 * Math.sin(turn + j * 0.3), o = [side * 3.6, 0.6, 32];
          laser(o, [o[0] + side * Math.cos(a) * 70, o[1] + Math.sin(a) * 70, 40], 0.025, c);
        }
      }
      const bc = lit(back, 1.6);
      for (let j = 0; j < 22; j++) {
        const a = j / 22 * 2 * Math.PI + twist * 0.5, c = Math.cos(a), sn = Math.sin(a);
        laser([c * 9, 8 + sn * 9, 110], [c * 45, 8 + sn * 45, 110], 0.06, bc);
      }
    } else if (fam === "sky") {
      // open sky over clouds, stepped towers on both sides, a glowing halo at the end
      for (const side of [-1, 1]) {
        for (let j = 0; j < 6; j++) {
          const z = 26 + j * 6.5, hgt = 3 + j * 2.4, x = side * (7 + j * 0.6);
          block(x, hgt / 2 - 3, z, 3.2, hgt + 6, 5.5);
          for (let w = 0; w < hgt / 1.6; w++) strip(x - side * 1.62, -1.5 + w * 1.6, z, 0.04, 0.08, 4.2, 0, ringC);
        }
      }
      const hc = lit(cen, 1.5, 0.4);
      for (let s = 0; s < 28; s++) {
        const a = s / 28 * 2 * Math.PI, c = Math.cos(a), sn = Math.sin(a);
        strip(c * 4.2, 9 + sn * 4.2, 96, 1.0, 0.16, 0.1, a + Math.PI / 2, hc);
      }
      sideLasers(10, 30); backRow();
    } else if (fam === "spooky") {
      // bare trees along a misty path, gravestones and fences beside it, a church with a spire at the end
      for (const tr of TREES) for (const [x, y, len, ang, th] of tr.parts) block(x, y, tr.z, len, th, th, ang);
      for (let j = 0; j < 12; j++) {
        const side = j % 2 ? 1 : -1, z = 6 + j * 3.3, x = side * (2.3 + (j * 37 % 10) / 7);
        block(x, -0.05, z, 0.5, 0.9, 0.14, (j % 3 - 1) * 0.12);
        block(x, 0.4, z, 0.36, 0.36, 0.14, Math.PI / 4);                // its rounded-off top
      }
      for (const side of [-1, 1]) for (let k = 0; k < 40; k++) block(side * 2.0, -0.2, 3 + k * 0.6, 0.04, 1.1, 0.04);
      for (const side of [-1, 1]) block(side * 2.0, 0.25, 15, 0.04, 0.05, 24);
      block(0, 7, 85, 5, 22, 5); block(0, 19.5, 85, 3.6, 3.6, 3.6, Math.PI / 4);   // the tower and its spire
      block(0, 24, 85, 1.6, 6, 1.6, Math.PI / 4);
      for (const side of [-1, 1]) { block(side * 7, 3, 86, 8, 12, 4); block(side * 7, 9, 86, 5.6, 5.6, 4, Math.PI / 4); }
      const wc = lit(cen, 1.3, 0.25);
      for (const [x, y] of [[0, 10], [0, 14], [-6, 4], [-8, 4], [6, 4], [8, 4]]) strip(x, y, 82.4, 0.6, 1.4, 0.1, 0, wc);
      const bc = lit(back, 1.6);
      for (const x of [-0.7, 0.7]) laser([x, -2, 80], [x, 60, 80], 0.12, bc);
      sideLasers(7, 22);
    } else {                                                 // stage
      // light pillars down both sides, trusses over the track with swinging spots, a wall of light panels
      for (let j = 0; j < 8; j++) {
        const z = 12 + j * 9;
        for (const side of [-1, 1]) { block(side * 6, 4, z, 0.45, 16, 0.45); strip(side * 5.76, 4, z, 0.05, 15, 0.05, 0, ringC); }
        block(0, 11, z, 12.5, 0.4, 0.4);
        for (const side of [-1, 1]) {
          const st = side < 0 ? left : right, turn = laserTurn(L, side < 0 ? 12 : 13, t), sw = 0.5 * Math.sin(turn + j * 1.1);
          laser([side * 3, 10.8, z], [side * 3 + Math.sin(sw) * 12, 10.8 - Math.cos(sw) * 12, z + 2], 0.05, lit(st, 1.3));
        }
      }
      const pc = lit(back, 1.4, 0.04);
      for (let a = 0; a < 8; a++) for (let b = 0; b < 4; b++) strip((a - 3.5) * 3.2, 1 + b * 3.2, 90, 2.9, 2.9, 0.1, 0, pc);
      block(0, 7, 90.2, 26.5, 13.5, 0.2);
    }
    // clouds and mist, lit by the haze
    let nc = 0;
    if (fam === "sky" || fam === "spooky") {                 // spooky: a low mist over the ground
      const low = fam === "spooky";
      for (const [x, y, z, s] of CLOUDS) {
        pos.copy(low ? V(Math.sign(x) * (1.9 + Math.abs(x) * 0.3), y * 0.15 - 0.1, z * 0.6) : V(x, y, z)); q.identity(); scl.set(s, s * (low ? 0.12 : 0.45), 1);
        clouds.setMatrixAt(nc++, m4.compose(pos, q, scl));
      }
      setCol(cloudMat.color, mix(mix(back.col, cen.col, 0.5), WHITE, 0.75), (fam === "spooky" ? 0.06 : 0.14) + 0.06 * amt);
    }
    clouds.count = nc;
    blocks.count = nBlk; strips.count = nStr; lasers.count = laserGlow.count = nLas;
    let n = 0;
    // stripes on the platform, coming at you at the note speed
    const ph = M.pos(t) % 2;
    n = 0;
    for (let zz = 2 - ph; zz < 78 && n < 40; zz += 2) placeAt(stripes, n++, 0, 0.003, zz, 0);
    stripes.count = n;
    // dust
    const dp = dustGeo.attributes.position;
    DUST.forEach(([x, y, z0], i) => { const z = ((z0 - M.pos(t) * 0.5) % 60 + 60) % 60 - 1; dp.setXYZ(i, x, y, -z); });
    dp.needsUpdate = true;

    // cubes; recently cut ones come apart
    const cnt = [0, 0];
    let na = 0, nd = 0, np = 0, ns = 0;
    const sp = sparkGeo.attributes.position, sc = sparkGeo.attributes.color;
    if (!lv.noteS) cutsOf(lv);                             // (strengths per cube)
    for (let i = lowerBound(lv.notes, t0); i < lv.notes.length && lv.notes[i][0] <= t1; i++) {
      const nt = lv.notes[i], [, x, y, c, d, a] = nt, z = M.z(nt[0], t), cc = c ? 1 : 0;
      if (z > far) continue;                                // (not in view yet: a slower stretch)
      if (z < 0) {
        const s = t - nt[0], life = 0.3;
        if (s > life) continue;
        const fade = 1 - s / life, ang = cutAngle(d, a), cx = laneX(x), cy = rowY(y);
        for (const side of [-1, 1]) {                       // the two halves part, fly on along the cut and drop
          if (np >= MAXP) break;
          const piece = pieces[np];
          const off = side * (0.05 + 1.1 * s), along = 1.4 * s, drop = 4 * s * s, spin = side * s * 3.2, shrink = 1 - 0.65 * s / life;
          m4.compose(pos.set(cx, cy - drop, -(0.8 * s)), q.setFromAxisAngle(Z, ang), scl.set(1, 1, 1));
          m4.multiply(m4b.makeTranslation(off, -along, 0)).multiply(m4b.makeRotationZ(spin)).multiply(m4b.makeScale(shrink, shrink, shrink));
          // the halves stay solid, the cut face glows white; they fade only at the end
          const P = piece.userData, op = s < 0.6 * life ? 1 : Math.max(0, 1 - (s - 0.6 * life) / (0.4 * life));
          piece.geometry = halfGeo[side < 0 ? 0 : 1]; piece.material = side < 0 ? P.left : P.right;
          P.body.color.copy(hand[cc]); P.body.emissive.copy(hand[cc]); P.body.opacity = op; P.cut.opacity = op;
          P.cut.color.copy(hand[cc]).lerp(new THREE.Color(1, 1, 1), 0.45).multiplyScalar(1.3 * (0.4 + 0.6 * (1 - s / life)));
          piece.matrixAutoUpdate = false; piece.matrix.copy(m4); piece.visible = true;
          np++;
        }
        let seed = (i * 7919 + 13) % 2147483647 || 1;
        const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
        const cs = Math.cos(ang), sn = Math.sin(ang), W3 = (u, w2, dy, zz) => [cx + u * cs - w2 * sn, cy + u * sn + w2 * cs - dy, -zz];
        tmpC.copy(hand[cc]).lerp(new THREE.Color(1, 1, 1), 0.55).multiplyScalar(2.5 * fade);
        const hard = lv.noteS ? lv.noteS[i] : 0.5, nsp = Math.round(16 + 30 * hard);   // a hard cut throws more, faster
        for (let k = 0; k < nsp && ns < MAXS; k++) {       // sparks: a fan of streaks
          const sd = rnd() < 0.5 ? -1 : 1, qa = (rnd() - 0.35) * 1.5, spd = (2 + rnd() * 4.5) * (0.8 + 0.5 * hard);
          const vu = sd * Math.cos(qa) * spd, vw = -Math.sin(qa) * spd, u0 = (rnd() - 0.5) * h;
          const at = tt => W3(u0 + vu * tt, vw * tt, 3 * tt * tt, -tt * 2);
          const p0 = at(Math.max(0, s - 0.06)), p1 = at(s);
          sp.setXYZ(ns * 2, ...p0); sp.setXYZ(ns * 2 + 1, ...p1);
          sc.setXYZ(ns * 2, tmpC.r * 0.3, tmpC.g * 0.3, tmpC.b * 0.3); sc.setXYZ(ns * 2 + 1, tmpC.r, tmpC.g, tmpC.b);
          ns++;
        }
        continue;
      }
      const slot = cnt[cc];
      cubes[cc] = room(cubes[cc], slot); halos[cc] = room(halos[cc], slot); faces[cc] = room(faces[cc], slot);
      if (d === 8) dots = room(dots, nd); else arrows = room(arrows, na);
      const e = riseK(z, far), cy = FLOOR_Y + (rowY(y) - FLOOR_Y) * e, ang = cutAngle(d, a) * (0.25 + 0.75 * e);
      const s = Math.max(0.05, Math.min(1, (far - z) / (far * 0.12 + 0.01)));   // grows in at the far end
      placeAt(halos[cc], cnt[cc], laneX(x), cy, z, ang, s * 1.12);
      placeAt(faces[cc], cnt[cc], laneX(x), cy, z, ang, s);
      placeAt(cubes[cc], cnt[cc]++, laneX(x), cy, z, ang, s);
      if (d === 8) placeAt(dots, nd++, laneX(x), cy, z, ang, s); else placeAt(arrows, na++, laneX(x), cy, z, ang, s);
    }
    for (let i = np; i < MAXP; i++) pieces[i].visible = false;
    cubes[0].count = halos[0].count = faces[0].count = cnt[0]; cubes[1].count = halos[1].count = faces[1].count = cnt[1]; arrows.count = na; dots.count = nd;
    sparkGeo.setDrawRange(0, ns * 2); sp.needsUpdate = sc.needsUpdate = true;
    done(cubes[0], cubes[1], halos[0], halos[1], faces[0], faces[1], arrows, dots, blocks, strips, clouds, lasers, laserGlow, stripes);

    // bombs; their rim takes the scene's light (a steady cool grey under it, so a dark stretch still shows them)
    const rimL = mix(mix(left.col, right.col, 0.5), cen.col, 0.4);
    const rimB = Math.min(1, 0.35 * (left.br + right.br) + 0.4 * cen.br + 0.3 * back.br);
    setCol(rimCol, rimL, 0.5 * rimB).add(tmpC.setRGB(0.2, 0.21, 0.25));
    let nb = 0, nsp = 0;
    for (let i = lowerBound(lv.bombs, t + 0.0); i < lv.bombs.length && lv.bombs[i][0] <= t1; i++) {
      const o = lv.bombs[i], z = M.z(o[0], t);
      if (z > far) continue;
      const y = rise(rowY(o[2]), z, far), x = laneX(o[1]), rot = o[0] * 3;
      bombs = room(bombs, nb); spikes = room(spikes, nsp + SPIKE_Q.length - 1);
      placeAt(bombs, nb++, x, y, z, rot);
      for (const sq of SPIKE_Q) {
        pos.set(x, y, -z); q.setFromAxisAngle(Z, rot).multiply(sq); scl.set(1, 1, 1);
        spikes.setMatrixAt(nsp++, m4.compose(pos, q, scl));
      }
    }
    bombs.count = nb; spikes.count = nsp; done(bombs, spikes);

    // walls
    let nw = 0, ne = 0;
    for (const wl of lv.walls) {
      if (wl[0] > t1 || wl[1] < t - 0.3) continue;
      const [, , x, y, wd, hh] = wl;
      const z0 = Math.max(M.z(wl[0], t), -0.6), z1 = Math.min(M.z(wl[1], t), far + 2);
      if (z1 <= z0) continue;
      const xa = (Math.min(x, x + wd) - 2) * LANE_W, xb = (Math.max(x, x + wd) - 2) * LANE_W;
      const ya = wallY(Math.min(y, y + hh)), yb = wallY(Math.max(y, y + hh));
      pos.copy(V((xa + xb) / 2, (ya + yb) / 2, (z0 + z1) / 2)); q.identity(); scl.set(xb - xa, yb - ya, z1 - z0);
      walls = room(walls, nw); edges = room(edges, ne + 11); glows = room(glows, ne + 11);
      walls.setMatrixAt(nw++, m4.compose(pos, q, scl));
      // the twelve edges: a bright core and a wider soft glow round it
      const T = 0.034, G = 0.1, xs = [xa, xb], ys = [ya, yb], zs = [z0, z1];
      const edge = (cx, cy, cz, lx, ly, lz) => {
        pos.copy(V(cx, cy, cz)); scl.set(lx + T, ly + T, lz + T); edges.setMatrixAt(ne, m4.compose(pos, q, scl));
        scl.set(lx + G, ly + G, lz + G); glows.setMatrixAt(ne++, m4.compose(pos, q, scl));
      };
      for (const yy of ys) for (const zz of zs) edge((xa + xb) / 2, yy, zz, xb - xa, 0, 0);
      for (const xx of xs) for (const zz of zs) edge(xx, (ya + yb) / 2, zz, 0, yb - ya, 0);
      for (const xx of xs) for (const yy of ys) edge(xx, yy, (z0 + z1) / 2, 0, 0, z1 - z0);
    }
    walls.count = nw; edges.count = glows.count = ne; done(walls, edges, glows);

    // arcs
    const live = new Set();
    for (const a of lv.arcs) {
      if (a.t > t1 || a.tt < t - 0.3) continue;
      if (M.z(a.t, t) > far) continue;
      const mesh = arcMesh(a, M);
      mesh.position.z = -M.z(a.t, t); mesh.visible = true; live.add(mesh);
    }
    for (const { mesh } of arcCache.values()) if (!live.has(mesh)) mesh.visible = false;

    // chain links
    const ln = [0, 0];
    for (const ch of lv.chains) {
      if (ch.t > t1 || ch.tt < t0) continue;
      const ang = -(Math.atan2(-(ch.ty - ch.y), ch.tx - ch.x) + Math.PI / 2);
      for (const k of chainLinks(ch)) {
        const z = M.z(k[0], t), cc = k[3] ? 1 : 0;
        if (z < 0 || z > far) continue;
        links[cc] = room(links[cc], ln[cc]);
        placeAt(links[cc], ln[cc]++, laneX(k[1]), rise(rowY(k[2]), z, far), z, ang);
      }
    }
    links[0].count = ln[0]; links[1].count = ln[1]; done(links[0], links[1]);

    // sabers
    const cuts = cutsOf(lv);
    for (const c of [0, 1]) {
      if (showSabers) updateSaber(sabers[c], cuts, c, t, hand[c]);
      else sabers[c].g.visible = sabers[c].trail.visible = false;
    }
    composer.render();
  }

  const opts = {};
  window.GL3D = { ok: true, render, opts, quality: () => quality, family: familyOf, bloom, scene };
  if (typeof fillPanel === "function") fillPanel();         // the panel can now name the scene family
}
