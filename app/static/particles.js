/* The hero particle field.
 *
 * The product reads letters out of noise, so the hero does that literally: a
 * drifting field of points that periodically converges into a Sinhala glyph,
 * holds, and dissolves back into flow.
 *
 * PERFORMANCE — this has to share a laptop CPU with TensorFlow.
 *
 * All motion lives in the vertex shader. Per frame the CPU sets two uniforms
 * and issues one draw call; particle positions are never touched by JavaScript.
 * The alternative — a PointsMaterial with positions updated in a JS loop and
 * re-uploaded each frame — is the natural way to do this in Three.js and is
 * exactly what would make an integrated GPU and a busy CPU fall over.
 *
 * Glow comes from additive blending of 2-3px points over a static CSS gradient,
 * never from large soft sprites. Twenty thousand 32px sprites would be twenty
 * million fragments a frame; twenty thousand 3px points is nothing.
 *
 * Five things stop the loop entirely: reduced-motion preference, the hero
 * scrolling out of view, the tab being hidden, an OCR request being in flight
 * (see 'sinlens:busy'), and a lost WebGL context. Plus an adaptive tier that
 * steps the particle count and pixel ratio down if frames run long.
 */

const canvas = document.getElementById('heroCanvas');
const hero = document.getElementById('hero');

const TIERS = [
  { name: 'low', count: 5000, dpr: 1.0 },
  { name: 'med', count: 10000, dpr: 1.25 },
  { name: 'high', count: 20000, dpr: 1.5 }
];
const START_TIER = 1;              // start at med; stepping up is cheap, stuttering is not
const MAX_PIXELS = 2560 * 1440;

// Glyphs the field settles into. Chosen to be visually distinct at low
// resolution -- a tangle of similar shapes reads as mush.
const GLYPHS = ['ස', 'ි', 'ං', 'ල'];
const TIMELINE = { flow: 6000, morphIn: 1600, hold: 2400, morphOut: 1200 };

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
    uMorph: { value: 0 },
    uAspect: { value: 1 },
    uPointer: { value: new THREE.Vector2(0, 0) },
    uScale: { value: 1 }
  };

  const material = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `
      uniform float uTime;
      uniform float uMorph;
      uniform float uAspect;
      uniform vec2  uPointer;
      uniform float uScale;

      attribute vec2  aSeed;
      attribute vec2  aTarget;
      attribute float aSize;
      attribute float aTint;

      varying float vTint;
      varying float vFade;

      void main() {
        // Cheap pseudo-curl: a few trig terms at different frequencies read as
        // a flow field without any noise texture or lookup.
        float t = uTime * 0.06;
        float a = aSeed.x * 6.2831853;
        float b = aSeed.y * 6.2831853;

        vec2 flow;
        flow.x = sin(a + t + sin(b * 1.7 + t * 0.7) * 1.4);
        flow.y = cos(b + t * 0.8 + sin(a * 1.3 - t * 0.6) * 1.2);

        // Push the field wide and shallow so it fills a hero band.
        flow *= vec2(1.05, 0.62);
        flow += 0.18 * vec2(sin(b * 3.1 + t * 1.9), cos(a * 2.7 - t * 1.6));

        vec2 pos = mix(flow, aTarget, uMorph);

        // Pointer repulsion, in aspect-corrected space so it stays circular.
        vec2 d = pos - uPointer;
        d.x *= uAspect;
        float dist = length(d);
        pos += normalize(d + 1e-6) * (0.12 / (1.0 + dist * 14.0));

        vTint = aTint;
        // Particles that are part of a glyph brighten as they arrive.
        vFade = 0.72 + 0.28 * uMorph * step(0.5, aSize);

        gl_Position = vec4(pos.x / uAspect, pos.y, 0.0, 1.0);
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
  let tier = START_TIER;

  /* ------------------------------------------------ glyph target sampling -- */

  // Rasterise a glyph once to an offscreen canvas and read back the ink pixel
  // positions. Must wait for the webfont, or this silently samples whatever
  // fallback face the browser had at the time -- and the failure is invisible,
  // because a fallback face renders *something*, just not the right shape.
  // `fonts.ready` alone is not enough: it resolves once nothing is pending, and
  // a face nothing has asked for yet is not pending. So ask first.
  try {
    await document.fonts.load("600 100px 'Noto Sans Sinhala'", GLYPHS.join(''));
  } catch (e) { /* fall through; fonts.ready may still settle it */ }
  await document.fonts.ready;

  function sampleGlyph(ch, wanted) {
    const size = 220;
    const off = document.createElement('canvas');
    off.width = off.height = size;
    const ctx = off.getContext('2d', { willReadFrequently: true });

    ctx.fillStyle = '#fff';
    ctx.font = `600 ${size * 0.78}px 'Noto Sans Sinhala', sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(ch, size / 2, size / 2);

    const data = ctx.getImageData(0, 0, size, size).data;
    const ink = [];
    for (let y = 0; y < size; y += 2) {
      for (let x = 0; x < size; x += 2) {
        if (data[(y * size + x) * 4 + 3] > 128) {
          // To clip space, y flipped, scaled to sit nicely in the hero.
          ink.push([(x / size - 0.5) * 1.25, -(y / size - 0.5) * 1.25]);
        }
      }
    }
    if (!ink.length) return null;

    const out = new Float32Array(wanted * 2);
    for (let i = 0; i < wanted; i++) {
      const p = ink[(Math.random() * ink.length) | 0];
      // Jitter so the glyph looks drawn in particles, not stencilled.
      out[i * 2] = p[0] + (Math.random() - 0.5) * 0.012;
      out[i * 2 + 1] = p[1] + (Math.random() - 0.5) * 0.012;
    }
    return out;
  }

  let glyphTargets = [];

  function buildGeometry(count) {
    const geometry = new THREE.BufferGeometry();
    const seed = new Float32Array(count * 2);
    const size = new Float32Array(count);
    const tint = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      seed[i * 2] = Math.random();
      seed[i * 2 + 1] = Math.random();
      // A minority of larger points gives the field depth; they are also the
      // ones the shader brightens when a glyph forms.
      size[i] = Math.random() < 0.16 ? 2.3 + Math.random() * 1.9 : 1.05 + Math.random() * 0.8;
      tint[i] = Math.random();
    }

    // Three needs a `position` attribute to infer the draw count.
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    geometry.setAttribute('aSeed', new THREE.BufferAttribute(seed, 2));
    geometry.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
    geometry.setAttribute('aTint', new THREE.BufferAttribute(tint, 1));
    geometry.setAttribute('aTarget', new THREE.BufferAttribute(new Float32Array(count * 2), 2));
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
    points = new THREE.Points(buildGeometry(count), material);
    points.frustumCulled = false;
    scene.add(points);

    glyphTargets = GLYPHS.map((ch) => sampleGlyph(ch, count)).filter(Boolean);
    if (glyphTargets.length) setGlyph(0);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, dpr));
    resize();
  }

  function setGlyph(index) {
    const target = glyphTargets[index % glyphTargets.length];
    if (!target || !points) return;
    points.geometry.getAttribute('aTarget').copyArray(target).needsUpdate = true;
  }

  function resize() {
    const w = hero.clientWidth;
    const h = hero.clientHeight;
    if (!w || !h) return;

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

  applyTier(START_TIER);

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
  let phaseStart = performance.now();
  let phase = 'flow';
  let glyphIndex = 0;

  // Adaptive tier: sample frame cost, then leave it alone. Capped, because
  // rebuilding a tier re-rasterises the glyphs and costs a visible hitch --
  // oscillating between two tiers forever would be worse than either.
  let samples = 0, accumulated = 0, settled = false, adaptations = 0;
  const MAX_ADAPTATIONS = 3;

  function morphFor(now) {
    const elapsed = now - phaseStart;
    if (phase === 'flow') {
      if (elapsed > TIMELINE.flow) { phase = 'morphIn'; phaseStart = now; }
      return 0;
    }
    if (phase === 'morphIn') {
      if (elapsed > TIMELINE.morphIn) { phase = 'hold'; phaseStart = now; return 1; }
      const t = elapsed / TIMELINE.morphIn;
      return t * t * (3 - 2 * t);              // smoothstep in
    }
    if (phase === 'hold') {
      if (elapsed > TIMELINE.hold) { phase = 'morphOut'; phaseStart = now; }
      return 1;
    }
    if (elapsed > TIMELINE.morphOut) {
      phase = 'flow';
      phaseStart = now;
      glyphIndex += 1;
      setGlyph(glyphIndex);                    // queue the next glyph while dispersed
      return 0;
    }
    const t = 1 - elapsed / TIMELINE.morphOut;
    return t * t * (3 - 2 * t);                // smoothstep out
  }

  function frame(now) {
    if (!running) return;
    const began = performance.now();

    uniforms.uTime.value = now * 0.001;
    uniforms.uMorph.value = glyphTargets.length ? morphFor(now) : 0;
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
      phaseStart = performance.now();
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

  canvas.addEventListener('webglcontextlost', (e) => {
    e.preventDefault();
    lost = true;
    update();
    fail();
  });

  update();
}
