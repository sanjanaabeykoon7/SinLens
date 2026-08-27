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
    favicon.svg       the brand mark, standalone
    favicon-32.png    fallback, rendered from favicon.svg
    fonts/            11 woff2 files
    vendor/           Three.js
```

Three scripts, deliberately separate: `ui.js` and `app.js` are classic deferred
scripts, `particles.js` is a module because it imports Three. A failure in the
particle module cannot take the scanner down with it.

## Page structure

Nav (fixed) · Hero · Metrics · Charset marquee · **Studio** · Comparison ·
How it works · Benchmarks · Footer.

- **The hero is always dark, in both themes.** `.forceDark` restates the dark
  tokens locally. The particle field only reads on black, and a light-mode
  version of it would be strictly worse. Light mode applies from the metrics
  band down.
- **The marquee is generated from the frozen charset**, not hardcoded:
  `app.sinhala_charset()` filters `sinlens/charset.json` to U+0D80–U+0DFF (76
  characters) and passes it to the template, which renders the list twice so
  the CSS `translate3d(-50%)` loop is seamless. The page therefore cannot drift
  from what the network can actually output.
- **Numbers on the page are real, and both are page-level**: 13.07% printed CER
  → 86.93% accuracy (100 pages assembled from 1,000 held-out test lines,
  `scripts/eval_printed_page_pipeline.py`, measured through the preprocessing
  the app serves as of 2026-08-23), and 23.35% handwritten CER → 76.65%
  accuracy (`scripts/eval_page_pipeline.py`). Same protocol, same CER
  definition, both read as whole pages — which is what the app does. **These are
  the canonical figures; `CLAUDE.md` holds the older ones and says plainly that
  they are superseded.** Two the tile has already outlived: 85.26% was
  *line-level* (10,000 pre-cropped lines, one Tesseract call each — an easier
  task than the deliverable), and 81.79% was the page figure under the *old*
  preprocessing. The benchmarks section carries the caveats from `CLAUDE.md` — a
  research site that hides them is worse, not better.
- **The results table is the handwritten model's own history**, not a
  cross-model comparison: legacy (56.94%, test-selected, kept only as a marker),
  the single fine-tune run that carried phases 1-3 (30.52% val / 26.83% test,
  line level), and the full-page pipeline (23.35%, page level). A "beam search +
  KenLM" row used to sit at the bottom marked *not run* — it is gone, because a
  row with no numbers in it invites a question about work that was never part of
  the deliverable.
- **Watch the direction of the line-vs-page gap; it is not the same for the two
  models.** Printed gets *worse* on a page (the layout analysis has to find the
  lines). Handwritten gets *better* — 26.83% line level to 23.35% page level —
  because the page path deskews each crop and splits over-wide lines, and the
  handwritten test crops carry a real tilt of their own. Same word, opposite
  sign; say which model you are talking about.

- **The metrics band is two tiles — one accuracy figure per model.** Accuracy is
  `100 − CER` on the same measurement and the tile's note carries the protocol
  and the CER: it is a restatement for a general reader, not a second result,
  and presenting it as an independent figure would be dishonest. The band was
  six tiles (each CER beside its accuracy, plus line-detection IoU and charset
  size) and used an explicitly placed three-column grid to keep pairs off a row
  break; with two tiles a plain `repeat(2, 1fr)` collapsing to one column at
  720px does the whole job.

## The comparison section — `#compare`, directly below the studio

Added 2026-08-27, at the supervisor's request: the site claimed two accuracy
figures and never said what the alternative scores. It sits **below the
scanner** so a visitor sees the thing work first and the justification second.

Every number in it is read out of **`output/eval_baselines.json`**, written by
`scripts/eval_baselines.py`. Edit that file's output, never the markup by hand.

| | SinLens | Tesseract stock `sin` | gap |
|---|---|---|---|
| printed, 100 pages / 1,000 lines | **13.07%** CER | 47.93% CER | −34.86 pts, 72.7% of errors removed |
| handwritten, 12 pages / 120 lines | **23.35%** CER | 80.49% CER | −57.14 pts, 71.0% removed |

Four decisions behind it, each of which a lecturer can and should poke at:

- **The baseline is the model SinLens was fine-tuned from.** Stock
  `sin.traineddata` is Google's Sinhala LSTM and `sin_sinlens_v5` starts from
  it, so the gap measures exactly what 30,000 lines of training bought. Any
  other baseline would be comparing two unrelated things.
- **`eval_baselines.py` does not re-measure SinLens.** It reads
  `eval_printed_page_pipeline.json` and `eval_page_pipeline.json` and runs only
  the baseline over the same pages. Re-measuring produced a *second*, slightly
  different printed figure — 12.55% instead of 13.07% — purely because the
  script sliced the test pool without the shuffle the canonical script applies
  first. Two published numbers for one thing is the failure mode; the script now
  guards against it by refusing to write a comparison unless the recorded run's
  page count, lines-per-page, seed **and reference-character total** all match.
- **The baseline gets every advantage.** Same assembled pages, the same adaptive
  preprocessing built for SinLens, the same PSM 6, the same empty-result retry.
  Only `lang` differs.
- **The bars are accuracy, not CER**, because a longer bar has to mean better. A
  CER bar grows as the model gets worse and reads backwards at a glance. The
  CER is printed next to each bar so nothing is hidden.

**The support table states capabilities, never statuses.** Its cells say
**"No model"** — the engine has no Sinhala to run — and `.is-na` styles them
faint so they are not misread as a bad score. A cell reading *"not evaluated"*
is not a finding and has no place in a results table; the row was originally
written that way for the cloud APIs and was rightly rejected. Every claim is
checked against the engine's own language list, dated **2026-08-27**, with the
URLs in `OTHER_ENGINES` in `scripts/eval_baselines.py`:

- **EasyOCR 1.7.2** — probed on the machine at run time, not quoted from its
  README: `easyocr.config` lists 86 languages and `si` is not one.
- **PaddleOCR, docTR** — no Sinhala recognition model published.
- **Google Cloud Vision** — Sinhala *is* listed, as `si` / `Sinh`, but under
  **Experimental** languages and for printed text only; it is absent from the
  supported handwriting scripts. Its printed cell reads "Cloud only" because
  the engine exists but needs a key and a network call. **Do not say Vision
  cannot read printed Sinhala** — say it is experimental, and that an offline
  deliverable cannot call it.
- **Azure AI Vision (Read)** — Sinhala is in neither the printed nor the
  handwritten list; handwriting is nine languages.
- **Amazon Textract** — six Latin-script languages, handwriting English only.

Re-verify before the viva. Vendors move languages between tiers, and Google
Vision's Sinhala row is the one most likely to change.

The handwritten row needs saying out loud when the section is presented: there
is **no off-the-shelf Sinhala handwriting recogniser** to compare against, so
the printed engine stands in. At 80.49% CER it is not reading the page. Read
that row as *nothing existing does this*, not as a close contest.

## The result panel — a page, not a text dump

Both models emit **one line of text per physical line of the page**. Rendered
verbatim in a `<p>` with `white-space: pre-wrap` that is faithful and unreadable:
a wrapped line arrives as its own line, so a two-word tail like "වේ." sat alone
in the middle of the panel looking like a paragraph of its own, and a section
heading looked exactly like body text. `renderDocument` in `app/static/app.js`
reflows those physical lines back into the blocks the page actually had —
heading, bullet, paragraph, page rule — **without changing a single character**.
It only decides where the newlines go.

`buildDocument` is the whole of it:

- **A line that wrapped is full and unpunctuated.** It runs to the measure and
  stops mid-clause. So a line joins the block above it only when that block's
  last physical line was ≥ 72% of the page's own measure *and* ended with no
  punctuation at all. Both conditions are needed: length alone swallows the
  heading under a full-width sentence, and punctuation alone does not save it,
  because **Tesseract reads a great many Sinhala full stops as commas** — the
  test document's every `.` came back as `,`.
- **The measure is the 90th percentile of the page's own line lengths**, not the
  maximum, so one runaway line cannot raise the bar above every real line.
- **Bullets**: a marker glyph only counts at the start of a line with whitespace
  and more text after it. The set includes what OCR turns bullets into (`•` is
  routinely read as `o`, `©`, `*`). A hollow marker nests one level **only when
  it differs from the marker the open list is already using** — OCR usually
  flattens both levels onto the same glyph, and inventing a hierarchy the text
  does not carry is worse than a flat list.
- **Headings**: short, unpunctuated, and followed by more text.
- `--- Page N ---` becomes a hairline rule with the number on it.

Because this is presentation and not measurement, the raw output stays one click
away: the **Raw** view in the panel header shows exactly what the model returned,
and **Copy and .txt always emit that raw text**, never the reflow. The invariant
to hold on to if this code is touched: stripping whitespace and bullet markers
from the reflowed blocks must give back exactly the characters the model
returned — the reflow may move newlines and nothing else.

When the models return nothing at all — every line blank, which is a real
outcome and not a crash — the panel says so and suggests what to try, because an
empty sheet reads as a broken app. That is a rendering decision only: the text
is still empty, the chips still say 0 characters, and Raw still shows exactly
what came back.

Typography: the sheet fills the panel and the measure is held by a `68ch`
column inside it — a 1440px line of Sinhala is unreadable, but so is a narrow
box floating in a wide panel. Line-height is 1.85 (Sinhala stacks vowel signs
above and below the base glyph, so it needs more leading than Latin; the old 2.0
was so airy that a wrapped line read as a new paragraph — real space between
blocks does that job instead). List items use a hanging indent so every wrapped
line aligns under the first word. The panel fades its bottom edge **only while
there is more text below**, so a hard crop mid-glyph never reads as a rendering
fault.

## The brand mark

The kombuva — Sinhala's ෙ vowel sign (U+0DD9) — redrawn as a monoline hook whose
spiral eye reads as a lens. It replaced a rounded gradient square with two bars,
which looked like a generic hamburger chip. **No container shape**: the mark is a
stroke on the background, because at 26–30px the box is the part that reads as
generic.

One `<symbol id="i-mark">` in the sprite in `index.html`, used by both lockups
(nav and footer) and duplicated as `static/favicon.svg`. `favicon-32.png` is
rendered from that SVG with headless Chrome and
`--default-background-color=00000000`; it exists only for anything that will not
take an SVG icon.

Three things about it that are easy to get wrong:

- **`gradientUnits="userSpaceOnUse"`, not the default.** An
  `objectBoundingBox` gradient renders *nothing* on a shape whose bounding box
  is zero on either axis — a horizontal line, say — and it also rescales per
  element, so two marks at different sizes would not match.
- **The gradient's `var(--accent)` stops resolve against `:root`, not against
  the element that uses the mark.** The gradient lives once in the sprite; the
  `<use>` shadow tree does not carry custom properties back to it. So the mark
  follows the theme globally, and a per-instance override has to be a `filter`
  instead. That is exactly what the un-stuck nav needs: light mode darkens the
  accents, which is correct on a light nav bar and in the footer, but the
  un-stuck nav floats over the hero, and **the hero is always black**.
- It survives 16px as a favicon only because the spiral is drawn open. Closing
  the eye, or going past ~3.6 stroke width, fills it into a blob.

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
> here. It would put 26,000 per-frame writes plus a buffer upload on the main
> thread, competing with TensorFlow. That is worse than raw WebGL, not safer.

Glow comes from additive blending of small points over a static CSS gradient
(`.hero__aurora`), never from large soft sprites: 26,000 32px sprites would be
26M fragments a frame, while 26,000 3px points is nothing.

The field drifts on a cheap pseudo-curl flow. **Most of the points are a
permanent particle wordmark reading "SinLens"**, large and centred behind the
copy; the rest stay in free flow around it. Word points carry `aWord = 1` and a
sampled `aTarget`, and the shader does `mix(flow, word, aWord)`.

**There is no assemble-on-load animation and no morph cycle.** `aWord` is fixed
per particle, so the word is complete on the first frame — the page never shows
a scatter resolving into a wordmark, and the CPU advances no per-frame state at
all. All that is uploaded each frame is `uTime` and the two eased pointer
components; the drift and the wobble come from `uTime` inside the shader.

**The shader works in clip space (−1..1 on both axes).** That is what makes the
field fill the viewport; only the word and the pointer radius correct for
aspect. It used to compute a square-ish field and divide x by the aspect at the
end, which pinned every particle into a band `1.05 / aspect` wide — on a 1900px
hero, a cloud down the middle with bare edges either side.

Targets are sampled once per tier by rasterising the word to an offscreen 2D
canvas (Sora 700) and reading back ink pixels, normalised so the ink box spans
x ∈ [−0.5, 0.5] with y to scale. **The font size used there does not set the
size on screen** — `resize()` fits the word to the canvas instead:

```
fitWidth  = 2 * (1 - 2 * PAD_X)                      // clip space is 2 wide
fitHeight = 2 * (1 - 2 * PAD_Y) / (wordAspect * aspect)
uWordScale = min(fitWidth, fitHeight)
```

`wordAspect` is the **measured ink** height/width from the sample, not the font
metrics — the two differ by ascender and side bearings, and it is the ink that
has to fit. `PAD_X` 0.07 / `PAD_Y` 0.12 leave a margin per side, and the x
margin is deliberately wider than the 0.075 clip units the pointer can shove a
point, so a letter never clips the edge when the cursor is beside it. Whichever
constraint binds wins, so the whole word is inside the viewport on a wide
desktop, a narrow phone and a squat window alike. `aTarget.y` is multiplied by
`uAspect` in the shader to undo clip space's non-square pixels, so the letters
stay in proportion. `uWordShift` is (0, 0) — centred.

Restrained, because it sits behind live copy, but not so restrained it stops
reading:

| | free field | wordmark |
|---|---|---|
| `vFade` | 0.72 | **0.40** |
| point size | 1.05–1.9, 16% at 2.3–4.2 | 1.9–2.9, even |
| motion | full flow | ±0.006 wobble only |

Word points are **bigger** than the flow's, not smaller. Spread across letters
1500px wide, 1px points at DPR 1 are sub-pixel dust that never resolves into a
word — the first attempt at this was invisible on the page and only legible in
an isolated screenshot. They stay *even* in size, though: a scatter of large
soft points smears the letterforms shut. Tint runs cyan → violet across the word
by target x. Pointer repulsion (0.075, falloff ÷12) applies to every point, word
included, so the letters part slightly under the cursor and settle back.

### Performance guards — all five are load-bearing

1. `prefers-reduced-motion: reduce` → the canvas is removed and no loop starts.
2. Hero out of view (IntersectionObserver) → loop stops.
3. Tab hidden (`visibilitychange`) → loop stops.
4. **OCR in flight → loop stops.** `app.js` dispatches `sinlens:busy` /
   `sinlens:idle` around every request. This is the guard that matters most:
   inference is CPU-bound TensorFlow in this same process.
5. WebGL context lost → loop stops; if `webglcontextrestored` arrives the tier
   is rebuilt and the loop resumes, and only after 3s of silence is the canvas
   removed and the gradient left. **Removing it immediately was wrong**: a
   context blip is routine (headless Chrome on SwiftShader loses and restores it
   on nearly every load, ~6ms apart) and it killed the hero for the whole
   session. Rebuilding is required, not optional — buffers and programs die
   with the context.

Plus an adaptive tier measured over ~90 frames after warmup, starting at MED so
a weak machine never sees a stuttering first impression:

| tier | particles | DPR | share on the word |
|---|---|---|---|
| HIGH | 26,000 | 1.5 | 52% |
| MED (start) | 14,000 | 1.25 | 58% |
| LOW | 9,000 | 1.0 | **70%** |

Counts went up with the full-viewport field: the same points now cover roughly
twice the area. **The word's share rises as the count falls** — at the bottom
tier the letters are what has to survive and a thinner drift around them is the
right thing to give up. With a flat share the low tier lost the wordmark
entirely, which is the one thing the hero is for.

**A software rasteriser starts at LOW**, without waiting ~90 frames for the
adaptive step to notice. `WEBGL_debug_renderer_info` matching
`swiftshader|llvmpipe|software|basic render` is the only profile where these
points are drawn by the CPU rather than the GPU, so it is the only one where the
hero could compete with inference for the thing inference needs.

Steps up under 10ms mean frame time, down over 20ms, capped at 3 adaptations
because each rebuild re-rasterises the glyphs and costs a visible hitch.
Backing store is capped at 2560×1440 regardless of DPR.

Every failure path ends at `.hero__aurora`, a static CSS gradient that is always
in the DOM. Nothing about the hero is required for the app to work.

### Two subtleties that bit

- `resize()` must derive DPR from the **tier**, never read it back from the
  renderer. Reading back and re-capping shrinks it slightly every resize, so the
  hero slowly goes soft as the window is dragged.
- `document.fonts.ready` alone is not enough before rasterising the word: it
  resolves when nothing is *pending*, and a face nothing has requested yet is
  not pending. `document.fonts.load("700 100px 'Sora'", WORD)` first. The
  failure is invisible — a fallback face renders *something*, just the wrong
  shape.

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
| `test_images/image_895.png` | printed | text `අන්ද` |

That last row changed with `sin_sinlens_v5`: the previous model read this
image as `පන්දු`, which is correct, and v5 does not. It is one image, not a
regression signal on its own — the model's measured figure is 14.74% CER over
10,000 held-out lines — but the row records what the served model actually
outputs, so a future change to it is visible.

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

**Headless produces only a handful of animation frames, whatever
`--virtual-time-budget` says** — it drives rAF from compositor frames, not from
the virtual clock, so anything time-based has barely started when the shot is
taken. The wordmark photographs correctly regardless, because it is formed on
frame one; this bit the earlier assemble-on-load version, which could only be
captured by disabling its own intro. Note that SwiftShader also trips the
software-renderer check, so a headless shot is always the **LOW tier** — the
worst case, not what real hardware shows.

Scratch screenshots go in `D:\claude\`, never the repo and never the shell's
working directory.
