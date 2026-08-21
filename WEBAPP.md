# SinLens web app — front-end and serving

Companion to `CLAUDE.md`, which covers the models and the research. This file
covers the Flask app and the site. Keep it updated as the app changes.

## What it is

A single-page Flask app that serves both OCR modes. Dark-first, full-bleed,
with a WebGL particle hero. Everything runs locally; nothing is uploaded.

Run it with `python app/app.py` (port 5000).

## Works fully offline — keep it that way

There are **no external requests at all**. Verify with:

```python
import re, urllib.request
html = urllib.request.urlopen('http://127.0.0.1:5000/').read().decode()
assert not re.search(r'(href|src)="https?://', html)
```

- **Fonts are self-hosted.** `scripts/vendor_fonts.py` downloads Sora, Inter,
  IBM Plex Mono and Noto Sans Sinhala from Google Fonts into
  `app/static/fonts/` and writes `app/static/fonts.css` with local URLs.
  394 KB, 11 woff2 files — Sora, Inter and Noto Sans Sinhala are variable
  fonts, so one file each covers every weight. Only the `latin`, `latin-ext`
  and `sinhala` subsets are kept.
  **This matters more than it looks:** with a Google Fonts `<link>`, an offline
  machine fell back to system fonts and Sinhala text then depended on the OS
  happening to ship a Sinhala face. Windows 11 does (Nirmala UI). That is luck.
- **Three.js is vendored** to `app/static/vendor/` (`three.module.min.js` +
  `three.core.min.js`, 750 KB). The module imports `./three.core.min.js`
  relatively, so both files must stay in the same directory.

Re-run `scripts/vendor_fonts.py` only to add or change a family. It needs
internet for that one step.

## Layout

```
app/
  app.py              routes; imports everything real from sinlens/
  templates/
    index.html        the whole page + an inline <symbol> icon sprite
  static/
    style.css         design tokens and every rule
    ui.js             theme, nav, reveals, count-up, marquee, eased scroll
    app.js            the scanner: upload, streaming progress, results
    particles.js      the hero field (ES module, imports Three.js)
    fonts.css         generated -- do not hand-edit
    fonts/            11 woff2 files
    vendor/           Three.js
```

Three scripts, deliberately separate: `ui.js` and `app.js` are classic deferred
scripts, `particles.js` is a module because it imports Three. A failure in the
particle module cannot take the scanner down with it.

## Page structure

Nav (fixed) · Hero · Metrics · Charset marquee · **Studio** · How it works ·
Benchmarks · Footer.

- **The hero is always dark, in both themes.** `.forceDark` restates the dark
  tokens locally. The particle field only reads on black, and a light-mode
  version of it would be strictly worse. Light mode applies from the metrics
  band down.
- **The marquee is generated from the frozen charset**, not hardcoded:
  `app.sinhala_charset()` filters `sinlens/charset.json` to U+0D80–U+0DFF (76
  characters) and passes it to the template, which renders the list twice so
  the CSS `translate3d(-50%)` loop is seamless. The page therefore cannot drift
  from what the network can actually output.
- **Numbers on the page are real**: 9.99% printed CER, 26.83% handwritten CER,
  95.0% line-detection IoU, 128 classes. The benchmarks section carries the
  caveats from `CLAUDE.md` — a research site that hides them is worse, not
  better.

## Routes

| route | purpose |
|---|---|
| `GET /` | the page |
| `POST /extract` | one-shot JSON. Unchanged, and the fallback |
| `POST /extract/stream` | same work, streamed as NDJSON |

Form fields: `image`, `mode` (`printed`/`handwritten`), `layout`
(`auto`/`line`/`page`, handwritten only).

Both routes share `read_request()` and `run_extraction()`, so they cannot drift.

### Streaming progress

`/extract/stream` emits one JSON object per line:

```
{"event":"stage","stage":"loading","message":"Loading the recogniser…","done":0,"total":0}
{"event":"stage","stage":"reading","message":"Reading the lines…","done":7,"total":12}
{"event":"result", …identical to the /extract payload…}
{"event":"error","error":"…"}
```

Recognition runs on a worker thread and pushes onto a `queue.Queue`; the request
thread drains it and yields. That inversion is necessary because a progress
callback is called synchronously from inside the work and cannot itself yield.
The upload is saved and the request parsed **before** the thread starts, because
the worker has no request context.

Once the first byte is sent the status code is fixed, so failures arrive as an
`error` event, not an HTTP error. The temp-file cleanup lives inside the worker's
`finally`, not the route's — in the route it would run before any work happened.

`sinlens/page.py` takes an optional `on_progress(stage, done, total)` on
`recognize_line`, `recognize_layout`, `recognize_page`, `recognize_auto` and
`recognize_pdf`. Purely additive: `None` is exactly the old behaviour, which is
why the 51 tests were unaffected. `_report()` swallows callback exceptions — a
disconnected client must not kill a recognition whose text the caller still wants.

Stages: `loading` → `rendering` (PDF) → `page` → `segmenting` → `detected` →
`reading`. Measured on a 14-line page: `loading` 4.7s on the first handwritten
request ever (TensorFlow import + weights), then ~1.1s per page warm. Surfacing
that first-load wait as its own stage is most of the perceived-quality win.

**Batch size stays at 16.** Measured on a 14-line page: batch 8 costs +20%,
batch 4 +61%, batch 2 +151%, purely in per-call overhead — compute is identical
because every line is padded to `MAX_WIDTH` regardless. Finer progress is not
worth that. Instead the client stays *indeterminate* until `done > 0`, so a
short page never shows a bar frozen at 0% that then snaps to 100%.

## The particle hero

`particles.js`. Three.js `Points` + a custom `ShaderMaterial`. **All motion is
in the vertex shader**: per frame the CPU sets two uniforms and issues one draw
call, and particle positions are never touched by JavaScript.

> The natural Three.js approach — `PointsMaterial` with positions updated in a
> JS loop and re-uploaded each frame — is the one thing that must not be done
> here. It would put 10,000 per-frame writes plus a buffer upload on the main
> thread, competing with TensorFlow. That is worse than raw WebGL, not safer.

Glow comes from additive blending of small points over a static CSS gradient
(`.hero__aurora`), never from large soft sprites: 20,000 32px sprites would be
20M fragments a frame, while 20,000 3px points is nothing.

The field drifts on a cheap pseudo-curl flow and periodically converges into a
Sinhala glyph, holds, and disperses — the product reads letters out of noise, so
the hero does it literally. Glyph targets are sampled once by rasterising to an
offscreen 2D canvas and reading back ink pixels.

### Performance guards — all five are load-bearing

1. `prefers-reduced-motion: reduce` → the canvas is removed and no loop starts.
2. Hero out of view (IntersectionObserver) → loop stops.
3. Tab hidden (`visibilitychange`) → loop stops.
4. **OCR in flight → loop stops.** `app.js` dispatches `sinlens:busy` /
   `sinlens:idle` around every request. This is the guard that matters most:
   inference is CPU-bound TensorFlow in this same process.
5. WebGL context lost → canvas removed, gradient remains.

Plus an adaptive tier measured over ~90 frames after warmup, starting at MED so
a weak machine never sees a stuttering first impression:

| tier | particles | DPR |
|---|---|---|
| HIGH | 20,000 | 1.5 |
| MED (start) | 10,000 | 1.25 |
| LOW | 5,000 | 1.0 |

Steps up under 10ms mean frame time, down over 20ms, capped at 3 adaptations
because each rebuild re-rasterises the glyphs and costs a visible hitch.
Backing store is capped at 2560×1440 regardless of DPR.

Every failure path ends at `.hero__aurora`, a static CSS gradient that is always
in the DOM. Nothing about the hero is required for the app to work.

### Two subtleties that bit

- `resize()` must derive DPR from the **tier**, never read it back from the
  renderer. Reading back and re-capping shrinks it slightly every resize, so the
  hero slowly goes soft as the window is dragged.
- `document.fonts.ready` alone is not enough before rasterising a glyph: it
  resolves when nothing is *pending*, and a face nothing has requested yet is
  not pending. `document.fonts.load(...)` first. The failure is invisible — a
  fallback face renders *something*, just the wrong shape.

## Scrolling and motion

Native scroll, deliberately. No wheel hijacking: a Lenis-style inertia layer
costs a composited transform every frame forever and would compete with
TensorFlow. The premium feel comes from easing and spacing instead —
IntersectionObserver reveals (opacity + transform only, so they stay on the
compositor), a count-up on the metrics, and a custom eased rAF scroll for
in-page anchors. Reduced motion collapses all of it.

## Gotchas

- **`[hidden] { display: none !important }` is required.** Any author `display`
  beats the UA stylesheet's `[hidden]` rule, so `.drop` and `.fail` being grid
  silently defeated the attribute the JS toggles — the error panel rendered on
  page load and the dropzone would never have hidden.
- Sinhala stacks vowel signs well outside the em box. The marquee needs
  `line-height: 2.1` or `overflow: hidden` shaves the marks off.
- `MAX_PDF_PAGES` (env `SINLENS_MAX_PDF_PAGES`, default 20) caps handwritten
  PDFs. Inference is CPU-only here and a page is one CRNN pass per line.
- Model output goes into the DOM with `textContent`, never `innerHTML`.

## Verifying a change

```
python -m pytest tests/ -q          # 51 tests; sinlens/ must stay green
python app/app.py
```

Then exercise every path — these are the results to expect:

| input | mode | `detail` |
|---|---|---|
| cropped line | handwritten | `single line` |
| multi-line page | handwritten | `N lines, deskewed ±X.Xdeg` |
| page, layout forced to `line` | handwritten | `single line`, output deliberately wrong |
| 2-page PDF | handwritten | `2 pages, N lines` |
| `test_images/image_895.png` | printed | text `පන්දු` |

Confirm stream events arrive **incrementally**, not buffered to the end, and
that `/extract` returns identical text to `/extract/stream`.

Screenshots without a browser driver: Chrome headless works.

```
chrome --headless=new --disable-gpu --hide-scrollbars \
  --force-prefers-reduced-motion --window-size=1440,5400 \
  --virtual-time-budget=10000 --screenshot=out.png http://127.0.0.1:5000/
```

Two traps. `--force-prefers-reduced-motion` makes it deterministic — without it
the shot lands mid-reveal and every element looks wrong, which is easy to
misread as a real bug. And the hero is `min-height: 100svh`, so a tall window
stretches it to fill the whole shot; temporarily pin it to a pixel height to
capture the page below. Add `--use-gl=swiftshader --enable-unsafe-swiftshader`
to see the particles (software-rendered, so it settles on a lower tier than real
hardware would).
