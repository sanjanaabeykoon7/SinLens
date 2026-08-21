/* The hero particle field.
 *
 * A slow drifting field of points, half of which is permanently arranged into
 * the word "SinLens" -- a large particle wordmark behind the copy. It is fully
 * formed on the first frame: no assemble-on-load sequence, nothing to sit
 * through. It is also deliberately dim, because it is background texture, not
 * a second headline.
 *
 * PERFORMANCE — this has to share a laptop CPU with TensorFlow.
 *
 * All motion lives in the vertex shader. Per frame the CPU sets three floats
 * (uTime and the eased pointer) and issues one draw call; particle positions
 * are never touched by JavaScript, and no per-frame state is advanced at all.
 * The alternative — a PointsMaterial with positions updated in a JS loop and
 * re-uploaded each frame — is the natural way to do this in Three.js and is
 * exactly what would make an integrated GPU and a busy CPU fall over.
 *
 * Glow comes from additive blending of 2-3px points over a static CSS gradient,
 * never from large soft sprites. Twenty-six thousand 32px sprites would be
 * twenty-six million fragments a frame; the same count at 3px is nothing.
 *
 * Five things stop the loop entirely: reduced-motion preference, the hero
 * scrolling out of view, the tab being hidden, an OCR request being in flight
 * (see 'sinlens:busy'), and a lost WebGL context that does not come back. Plus
 * an adaptive tier that steps the particle count and pixel ratio down if frames
 * run long, and a check for a software rasteriser -- the one profile where the
 * points would be drawn on the CPU -- which starts at the bottom tier.
 */

const WORD = 'SinLens';

const canvas = document.getElementById('heroCanvas');
const hero = document.getElementById('hero');

// The field fills the whole viewport and the wordmark is most of the width, so
// both need points to read as anything but dust. `word` is the share spent on
// the letters, and it RISES as the count falls: at the bottom tier the word is
// what has to survive, and a thinner drift around it is the right thing to
// give up. Measured the other way round -- a flat share -- the low tier lost
// the word completely.
const TIERS = [
  { name: 'low',  count: 9000,  dpr: 1.0,  word: 0.70 },
  { name: 'med',  count: 14000, dpr: 1.25, word: 0.58 },
  { name: 'high', count: 26000, dpr: 1.5,  word: 0.52 }
];
const START_TIER = 1;              // start at med; stepping up is cheap, stuttering is not
const MAX_PIXELS = 2560 * 1440;

// Margin left around the wordmark, as a fraction of the viewport per side.
// The pointer can push a point ~0.075 clip units (3.7% of the width) outward,
// so the margin has to be comfortably larger than that or a letter clips the
// edge when the cursor is beside it.
const PAD_X = 0.07;
const PAD_Y = 0.12;

function fail() {
  // .hero__aurora is always in the DOM and is the fallback: a static gradient.
  if (canvas) canvas.remove();
}

if (!canvas || !hero) {
  fail();
} else if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  // Honour the preference completely: no loop is ever started. The aurora
  // gradient behind the canvas still gives the hero its depth.
  fail();
} else {
  boot().catch(fail);
}

async function boot() {
  const THREE = await import('./vendor/three.module.min.js');

  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: false,
    alpha: true,
    powerPreference: 'low-power'
  });
  renderer.setClearColor(0x000000, 0);

  const scene = new THREE.Scene();
  // Orthographic in clip space: the shader works in -1..1 and handles aspect
  // itself, so a resize never needs the camera rebuilt.
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

  const uniforms = {
    uTime: { value: 0 },
    uAspect: { value: 1 },
    uPointer: { value: new THREE.Vector2(0, 0) },
    uScale: { value: 1 },
    uWordScale: { value: 1 },      // set in resize(); the word tracks hero width
    uWordShift: { value: new THREE.Vector2(0, 0) }
  };

  const material = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `
      uniform float uTime;
      uniform float uAspect;
      uniform vec2  uPointer;
      uniform float uScale;
      uniform float uWordScale;
      uniform vec2  uWordShift;

      attribute vec2  aSeed;
      attribute vec2  aTarget;
      attribute float aSize;
      attribute float aTint;
      attribute float aWord;      // 1.0 for the wordmark, 0.0 for the free field

      varying float vTint;
      varying float vFade;

      void main() {
        // EVERYTHING BELOW IS IN CLIP SPACE (-1..1 on both axes), so the field
        // fills the viewport at any aspect. Only shapes that must stay
        // proportional -- the word, the pointer's radius -- correct for aspect
        // explicitly. Doing the reverse (working square, then dividing x by the
        // aspect at the end) is what pinned the field into a narrow band in the
        // middle of a wide hero.
        float t = uTime * 0.022;
        float a = aSeed.x * 6.2831853;
        float b = aSeed.y * 6.2831853;

        // Cheap pseudo-curl: a few trig terms at different frequencies read as
        // a flow field without any noise texture or lookup. Slow on purpose --
        // the hero should breathe, not swirl.
        vec2 flow;
        flow.x = sin(a + t + sin(b * 1.7 + t * 0.7) * 1.4);
        flow.y = cos(b + t * 0.8 + sin(a * 1.3 - t * 0.6) * 1.2);

        // Slightly past the edges: the field runs off-screen rather than
        // stopping in a visible oval.
        flow *= vec2(1.06, 1.02);
        flow += 0.12 * vec2(sin(b * 3.1 + t * 1.5), cos(a * 2.7 - t * 1.3));

        // The wordmark. aTarget is the ink box normalised to unit WIDTH, so
        // uWordScale is directly its clip-space width; y is multiplied by the
        // aspect to undo clip space's non-square pixels and keep the letters
        // in proportion. Plus a small per-particle wobble, so they shimmer
        // without ever losing their shape.
        vec2 word = vec2(aTarget.x, aTarget.y * uAspect) * uWordScale + uWordShift;
        word += vec2(
          sin(uTime * 0.55 + a * 3.0),
          cos(uTime * 0.47 + b * 3.0)
        ) * 0.006;

        // No animated blend: aWord is fixed per particle, so the word is fully
        // formed on the first frame. There is no assemble-on-load sequence to
        // wait through, and nothing per-frame for the CPU to advance.
        vec2 pos = mix(flow, word, aWord);

        // Pointer repulsion. Measured and applied in aspect-corrected space so
        // the hole it opens is round, not an ellipse.
        vec2 d = (pos - uPointer) * vec2(uAspect, 1.0);
        float dist = length(d);
        vec2 push = normalize(d + 1e-6) * (0.075 / (1.0 + dist * 12.0));
        pos += vec2(push.x / uAspect, push.y);

        vTint = aTint;
        // The word sits well under the free field in brightness. It is
        // background texture behind live copy, not a second headline.
        vFade = mix(0.72, 0.40, aWord);

        gl_Position = vec4(pos, 0.0, 1.0);
        gl_PointSize = aSize * uScale;
      }
    `,
    fragmentShader: `
      precision mediump float;
      varying float vTint;
      varying float vFade;

      void main() {
        // Round, soft-edged point. No texture: the falloff is analytic.
        float d = length(gl_PointCoord - vec2(0.5));
        if (d > 0.5) discard;
        float alpha = smoothstep(0.5, 0.05, d) * vFade;

        vec3 cyan   = vec3(0.133, 0.827, 0.933);
        vec3 violet = vec3(0.655, 0.545, 0.980);
        vec3 colour = mix(cyan, violet, vTint);

        gl_FragColor = vec4(colour, alpha * 0.95);
      }
    `
  });

  let points = null;

  // A software rasteriser (SwiftShader, llvmpipe, Microsoft Basic Render) draws
  // every point on the CPU -- the one machine profile where this hero could
  // actually compete with inference. Start it at the bottom tier instead of
  // waiting ~90 frames for the adaptive step to notice.
  function isSoftwareRenderer() {
    try {
      const gl = renderer.getContext();
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      const name = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
      return /swiftshader|llvmpipe|software|basic render/i.test(name);
    } catch (e) {
      return false;
    }
  }

  let tier = isSoftwareRenderer() ? 0 : START_TIER;

  /* ------------------------------------------------- word target sampling -- */

  // Rasterise the word once to an offscreen canvas and read back the ink pixel
  // positions. Must wait for the webfont, or this silently samples whatever
  // fallback face the browser had at the time -- and the failure is invisible,
  // because a fallback face renders *something*, just not the right shape.
  // `fonts.ready` alone is not enough: it resolves once nothing is pending, and
  // a face nothing has asked for yet is not pending. So ask first.
  try {
    await document.fonts.load("700 100px 'Sora'", WORD);
  } catch (e) { /* fall through; fonts.ready may still settle it */ }
  await document.fonts.ready;

  // Ink-box height / width of the last sample, so resize() can fit the word to
  // the canvas instead of trusting a font size chosen here.
  let wordAspect = 0;

  // Returns targets normalised so the word's ink box spans x in [-0.5, 0.5],
  // with y to scale. One uniform then sizes it to whatever the hero is.
  function sampleWord(text, wanted) {
    const W = 1280, H = 320;
    const off = document.createElement('canvas');
    off.width = W;
    off.height = H;
    const ctx = off.getContext('2d', { willReadFrequently: true });

    ctx.fillStyle = '#fff';
    ctx.font = `700 ${H * 0.62}px 'Sora', system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.letterSpacing = '2px';           // ignored where unsupported; harmless
    ctx.fillText(text, W / 2, H / 2);

    const data = ctx.getImageData(0, 0, W, H).data;
    const ink = [];
    let minX = W, maxX = 0, minY = H, maxY = 0;
    // Step 2px: enough resolution for 4-8k points, a quarter of the readback work.
    for (let y = 0; y < H; y += 2) {
      for (let x = 0; x < W; x += 2) {
        if (data[(y * W + x) * 4 + 3] > 128) {
          ink.push(x, y);
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (!ink.length) return null;

    const span = Math.max(1, maxX - minX);
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const n = ink.length / 2;

    // Measured from the ink, not from the font size: the two differ by
    // ascender and side bearings, and it is the ink that has to fit.
    wordAspect = (maxY - minY) / span;

    const out = new Float32Array(wanted * 2);
    for (let i = 0; i < wanted; i++) {
      const p = (Math.random() * n) | 0;
      // Jitter so the word looks drawn in particles, not stencilled out.
      out[i * 2] = (ink[p * 2] - cx) / span + (Math.random() - 0.5) * 0.006;
      out[i * 2 + 1] = -(ink[p * 2 + 1] - cy) / span + (Math.random() - 0.5) * 0.006;
    }
    return out;
  }

  let wordTarget = null;

  function buildGeometry(count) {
    const geometry = new THREE.BufferGeometry();
    const seed = new Float32Array(count * 2);
    const size = new Float32Array(count);
    const tint = new Float32Array(count);
    const word = new Float32Array(count);
    const target = new Float32Array(count * 2);

    // Sampled at the tier's own share, so a lower tier thins the letters
    // evenly rather than dropping their tail.
    const wordCount = wordTarget ? Math.floor(count * TIERS[tier].word) : 0;

    for (let i = 0; i < count; i++) {
      seed[i * 2] = Math.random();
      seed[i * 2 + 1] = Math.random();

      if (i < wordCount) {
        word[i] = 1;
        target[i * 2] = wordTarget[i * 2];
        target[i * 2 + 1] = wordTarget[i * 2 + 1];
        // Even, and bigger than the flow's small points. At this scale the
        // letters are wide and thinly populated, and 1px points at DPR 1 come
        // out as sub-pixel dust that never resolves into a word.
        size[i] = 1.9 + Math.random() * 1.0;
        // Tint runs cyan -> violet across the word, left to right.
        tint[i] = Math.min(1, Math.max(0, target[i * 2] + 0.5));
      } else {
        // A minority of larger points gives the free field its depth.
        size[i] = Math.random() < 0.16 ? 2.3 + Math.random() * 1.9 : 1.05 + Math.random() * 0.8;
        tint[i] = Math.random();
      }
    }

    // Three needs a `position` attribute to infer the draw count.
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seed, 2));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    geometry.setAttribute('aTint', new THREE.BufferAttribute(tint, 1));
    geometry.setAttribute('aWord', new THREE.BufferAttribute(word, 1));
    geometry.setAttribute('aTarget', new THREE.BufferAttribute(target, 2));
    geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 10);
    return geometry;
  }

  function applyTier(next) {
    tier = Math.max(0, Math.min(TIERS.length - 1, next));
    const { count, dpr } = TIERS[tier];

    if (points) {
      points.geometry.dispose();
      scene.remove(points);
    }
    // Re-sample at this tier's word share; the buffer is consumed by
    // buildGeometry immediately below.
    wordTarget = sampleWord(WORD, Math.floor(count * TIERS[tier].word));

    points = new THREE.Points(buildGeometry(count), material);
    points.frustumCulled = false;
    scene.add(points);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, dpr));
    resize();
  }

  function resize() {
    const w = hero.clientWidth;
    const h = hero.clientHeight;
    if (!w || !h) return;

    // Fit the word to the canvas rather than to a font size. uWordScale is its
    // clip-space width and clip space is 2 wide, so the width fit is simply
    // 2 * (1 - 2 * padding). The height fit uses the *measured* ink aspect: the
    // word's clip-space height is wordAspect * aspect * scale, because clip
    // space y covers h pixels where x covers w. Whichever binds, wins, so the
    // whole word is always inside the viewport with a margin -- wide desktop,
    // narrow phone or a squat window alike.
    const aspect = w / h;
    const fitWidth = 2 * (1 - 2 * PAD_X);
    const fitHeight = wordAspect
      ? (2 * (1 - 2 * PAD_Y)) / (wordAspect * aspect)
      : fitWidth;
    uniforms.uWordScale.value = Math.min(fitWidth, fitHeight);
    // Centred. It reads as a watermark behind the copy, which is why it is
    // dim rather than tucked out of the way.
    uniforms.uWordShift.value.set(0, 0);

    // Always derive from the tier's DPR, never from the renderer's current one.
    // Reading it back and re-capping shrinks it a little on every resize, so
    // the hero would slowly go soft as the window is dragged.
    const wanted = Math.min(window.devicePixelRatio || 1, TIERS[tier].dpr);
    // Hard cap the backing store: a 4K display would otherwise quadruple the
    // fill cost for no visible gain at this point size.
    const capped = Math.min(wanted, Math.sqrt(MAX_PIXELS / (w * h)));
    renderer.setPixelRatio(Math.max(1, capped));

    renderer.setSize(w, h, false);
    uniforms.uAspect.value = w / h;
    uniforms.uScale.value = renderer.getPixelRatio() * (w < 700 ? 0.8 : 1);
  }

  applyTier(tier);

  /* --------------------------------------------------------------- input -- */

  // Written here, read in the loop. Never do work per pointer event.
  let pointerTarget = { x: 0, y: 0 };
  hero.addEventListener('pointermove', (e) => {
    const r = hero.getBoundingClientRect();
    pointerTarget.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    pointerTarget.y = -(((e.clientY - r.top) / r.height) * 2 - 1);
  }, { passive: true });
  hero.addEventListener('pointerleave', () => { pointerTarget = { x: 0, y: 0 }; }, { passive: true });

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resize, 150);
  }, { passive: true });

  /* ---------------------------------------------------------------- loop -- */

  let running = false;
  let rafId = 0;
  let visible = true, tabActive = true, busy = false, lost = false;

  // Adaptive tier: sample frame cost, then leave it alone. Capped, because
  // rebuilding a tier re-rasterises the word and costs a visible hitch --
  // oscillating between two tiers forever would be worse than either.
  let samples = 0, accumulated = 0, settled = false, adaptations = 0;
  const MAX_ADAPTATIONS = 3;

  function frame(now) {
    if (!running) return;
    const began = performance.now();

    uniforms.uTime.value = now * 0.001;
    // Ease the pointer so the field never snaps.
    uniforms.uPointer.value.x += (pointerTarget.x - uniforms.uPointer.value.x) * 0.06;
    uniforms.uPointer.value.y += (pointerTarget.y - uniforms.uPointer.value.y) * 0.06;

    renderer.render(scene, camera);

    if (!settled) {
      samples += 1;
      if (samples > 30) {                      // ignore warmup frames
        accumulated += performance.now() - began;
        if (samples > 90) {
          const mean = accumulated / (samples - 30);
          if (mean > 20 && tier > 0) { applyTier(tier - 1); adaptations += 1; }
          else if (mean < 10 && tier < TIERS.length - 1) { applyTier(tier + 1); adaptations += 1; }
          else settled = true;
          samples = 0; accumulated = 0;
          // Nothing left to give at the bottom tier, and no endless hunting.
          if (adaptations >= MAX_ADAPTATIONS || (tier === 0 && mean > 20)) settled = true;
        }
      }
    }

    rafId = requestAnimationFrame(frame);
  }

  function update() {
    const should = visible && tabActive && !busy && !lost;
    if (should === running) return;
    running = should;
    if (running) {
      rafId = requestAnimationFrame(frame);
    } else {
      cancelAnimationFrame(rafId);
    }
  }

  new IntersectionObserver((entries) => {
    visible = entries[0].isIntersecting;
    update();
  }, { threshold: 0.02 }).observe(hero);

  document.addEventListener('visibilitychange', () => {
    tabActive = !document.hidden;
    update();
  });

  // Recognition is CPU-bound TensorFlow in this same process. Stop rendering
  // entirely while it runs -- this is the guard that matters most on a laptop.
  window.addEventListener('sinlens:busy', () => { busy = true; update(); });
  window.addEventListener('sinlens:idle', () => { busy = false; update(); });

  // A lost context is not always fatal -- the browser often restores it within
  // a frame or two (headless Chrome on SwiftShader does it on nearly every
  // load). Stop the loop, wait, and only fall back to the gradient if no
  // restore arrives. preventDefault() is what makes a restore possible at all.
  let restoreTimer = 0;
  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    lost = true;
    update();
    clearTimeout(restoreTimer);
    restoreTimer = setTimeout(fail, 3000);
  });

  canvas.addEventListener('webglcontextrestored', () => {
    clearTimeout(restoreTimer);
    lost = false;
    applyTier(tier);          // buffers and programs died with the context
    update();
  });

  update();
}
