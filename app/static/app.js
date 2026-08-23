/* The scanner: upload, progress, results.
 *
 * Progress is real. `/extract/stream` returns newline-delimited JSON as the work
 * happens -- loading the recogniser, deskewing, then one event per batch of
 * lines -- so the stage text and the line counter are reporting the server's
 * actual position rather than animating a guess. `/extract` is still there and
 * is used verbatim if streaming is unavailable or fails.
 */
(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };

  var dropzone = $('dropzone'), fileInput = $('fileInput'), dropSub = $('dropSub');
  var work = $('work'), previewImg = $('previewImg');
  var previewPdf = $('previewPdf'), previewPdfName = $('previewPdfName');
  var workStage = $('workStage'), workDetail = $('workDetail'), workTimer = $('workTimer');
  var ring = $('ring'), ringFill = $('ringFill'), ringPct = $('ringPct');
  var result = $('result'), resultDoc = $('resultDoc'), resultRaw = $('resultRaw');
  var viewToggle = $('viewToggle'), resultPaper = $('resultPaper');
  var resultLabel = $('resultLabel'), resultMeta = $('resultMeta');
  var copyBtn = $('copyBtn'), copyLabel = $('copyLabel'), downloadBtn = $('downloadBtn');
  var resetBtn = $('resetBtn');
  var errorBox = $('error'), errorText = $('errorText'), errorResetBtn = $('errorResetBtn');
  var modePrinted = $('modePrinted'), modeHandwritten = $('modeHandwritten');
  var layoutRow = $('layoutRow'), layoutToggle = $('layoutToggle'), layoutNote = $('layoutNote');

  var RING_CIRCUMFERENCE = 125.6;   // 2 * pi * r, r = 20 in the SVG

  var mode = 'printed';
  var layout = 'auto';
  var baseName = 'sinlens';
  var timerId = null;
  var objectUrl = null;
  var rawText = '';       // the model's output, verbatim: what Copy and .txt emit

  /* ---------------------------------------------------------- controls --- */

  var LAYOUT_NOTES = {
    auto: 'Detects whether the upload is one cropped line or a whole page.',
    line: 'Treats the image as a single pre-cropped line of text.',
    page: 'Deskews the page, finds every line, and reads them top to bottom.'
  };

  function setMode(next) {
    mode = next;
    var hw = next === 'handwritten';
    modePrinted.classList.toggle('is-active', !hw);
    modeHandwritten.classList.toggle('is-active', hw);
    modePrinted.setAttribute('aria-selected', String(!hw));
    modeHandwritten.setAttribute('aria-selected', String(hw));
    layoutRow.hidden = !hw;
    dropSub.textContent = hw
      ? 'or click to browse · a cropped line, a full page, or a PDF'
      : 'or click to browse · JPG, PNG, PDF';
  }

  modePrinted.addEventListener('click', function () { setMode('printed'); });
  modeHandwritten.addEventListener('click', function () { setMode('handwritten'); });

  layoutToggle.addEventListener('click', function (e) {
    var btn = e.target.closest('.seg');
    if (!btn) return;
    layout = btn.dataset.layout;
    layoutToggle.querySelectorAll('.seg').forEach(function (b) {
      var on = b === btn;
      b.classList.toggle('is-active', on);
      b.setAttribute('aria-checked', String(on));
    });
    layoutNote.textContent = LAYOUT_NOTES[layout];
  });

  /* ---------------------------------------------------------- dropzone --- */

  dropzone.addEventListener('click', function () { fileInput.click(); });
  dropzone.addEventListener('keydown', function (e) {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
  });

  ['dragenter', 'dragover'].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.add('is-over');
    });
  });
  ['dragleave', 'drop'].forEach(function (evt) {
    dropzone.addEventListener(evt, function (e) {
      e.preventDefault();
      dropzone.classList.remove('is-over');
    });
  });
  dropzone.addEventListener('drop', function (e) {
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', function () {
    if (fileInput.files[0]) handleFile(fileInput.files[0]);
  });

  /* ---------------------------------------------------------- progress --- */

  function setIndeterminate() {
    ring.dataset.indeterminate = 'true';
    ringFill.style.strokeDashoffset = '';
    ringPct.textContent = '';
  }

  function setProgress(done, total) {
    if (!total) { setIndeterminate(); return; }
    ring.dataset.indeterminate = 'false';
    var fraction = Math.max(0, Math.min(1, done / total));
    ringFill.style.strokeDashoffset = String(RING_CIRCUMFERENCE * (1 - fraction));
    ringPct.textContent = Math.round(fraction * 100) + '%';
  }

  function startTimer() {
    var began = Date.now();
    workTimer.textContent = '0.0s';
    timerId = setInterval(function () {
      workTimer.textContent = ((Date.now() - began) / 1000).toFixed(1) + 's';
    }, 100);
  }

  function stopTimer() {
    if (timerId) { clearInterval(timerId); timerId = null; }
  }

  function showStage(message, done, total) {
    workStage.textContent = message;

    if (!total) { setIndeterminate(); return; }

    workDetail.textContent = '';
    workDetail.append(done + ' / ' + total + ' lines · ');
    workDetail.append(workTimer);

    // Lines are recognised in batches of 16 because smaller batches are much
    // slower -- measured on a 14-line page, batch 4 costs 61% more time and
    // batch 2 costs 151% more, for nothing but a smoother bar. So a short page
    // produces a single update. Rather than show a bar frozen at 0% and then
    // snap to 100%, stay indeterminate until there is real progress to report.
    if (done > 0) setProgress(done, total); else setIndeterminate();
  }

  /* ------------------------------------------------------------ upload --- */

  function handleFile(file) {
    var isPdf = /\.pdf$/i.test(file.name);
    baseName = file.name.replace(/\.[^.]+$/, '') || 'sinlens';

    dropzone.hidden = true;
    result.hidden = true;
    errorBox.hidden = true;
    work.hidden = false;

    workStage.textContent = 'Uploading…';
    workDetail.innerHTML = '';
    workDetail.append(workTimer);
    setIndeterminate();
    startTimer();

    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    if (isPdf) {
      previewImg.hidden = true;
      previewPdf.hidden = false;
      previewPdfName.textContent = file.name;
    } else {
      previewPdf.hidden = true;
      previewImg.hidden = false;
      objectUrl = URL.createObjectURL(file);
      previewImg.src = objectUrl;
    }

    // Recognition is CPU-bound TensorFlow in this same process. Tell the hero
    // to stop rendering so the two are never competing for the CPU.
    window.dispatchEvent(new CustomEvent('sinlens:busy'));

    var body = new FormData();
    body.append('image', file);
    body.append('mode', mode);
    body.append('layout', layout);

    send(body).catch(function () {
      finish();
      showError('Something went wrong while contacting the server.');
    });
  }

  function finish() {
    stopTimer();
    work.hidden = true;
    window.dispatchEvent(new CustomEvent('sinlens:idle'));
  }

  function send(body) {
    if (!window.fetch || !window.ReadableStream) return sendPlain(body);

    return fetch('/extract/stream', { method: 'POST', body: body })
      .then(function (response) {
        if (!response.ok || !response.body) throw new Error('no stream');
        return readStream(response.body.getReader());
      })
      .catch(function () {
        // Any streaming failure -- an old browser, a proxy that buffers, a
        // server without the route -- falls back to the plain endpoint.
        return sendPlain(body);
      });
  }

  function sendPlain(body) {
    workStage.textContent = 'Reading…';
    setIndeterminate();
    return fetch('/extract', { method: 'POST', body: body })
      .then(function (r) { return r.json(); })
      .then(function (data) {
        finish();
        if (data.error) showError(data.error); else showResult(data);
      });
  }

  function readStream(reader) {
    var decoder = new TextDecoder();
    var buffer = '';
    var settled = false;

    function handle(line) {
      if (!line.trim()) return;
      var event;
      try { event = JSON.parse(line); } catch (e) { return; }

      if (event.event === 'stage') {
        showStage(event.message || 'Working…', event.done || 0, event.total || 0);
      } else if (event.event === 'result') {
        settled = true;
        finish();
        showResult(event);
      } else if (event.event === 'error') {
        settled = true;
        finish();
        showError(event.error);
      }
    }

    return reader.read().then(function step(chunk) {
      if (chunk.done) {
        if (buffer) handle(buffer);
        if (!settled) { finish(); showError('The server closed the connection early.'); }
        return;
      }
      buffer += decoder.decode(chunk.value, { stream: true });
      var lines = buffer.split('\n');
      buffer = lines.pop();                 // keep the trailing partial line
      lines.forEach(handle);
      return reader.read().then(step);
    });
  }

  /* ----------------------------------------------------------- results --- */

  /* Rendering the result.
   *
   * Both models emit one line of text per physical line of the page, which is
   * faithful and unreadable: a wrapped line arrives as its own line, so a
   * two-word tail lands alone in the middle of the panel looking like a
   * paragraph of its own. `buildDocument` reflows those physical lines back
   * into the blocks the page actually had -- heading, bullet, paragraph --
   * WITHOUT changing a single character: it only decides where the newlines
   * go. The Raw view shows the model's output exactly as it arrived, and Copy
   * and .txt always emit that raw text, never the reflow.
   *
   * The joining rule is the one property of a set page we can rely on: a line
   * that wrapped is FULL -- it runs to the measure -- and it stops mid-clause,
   * with no punctuation at the end. A line that ends its block is short, or
   * punctuated, or both. Requiring both conditions is what keeps a heading
   * ("බැරකම් වර්ග දෙකකි") from being swallowed by the full-width sentence
   * above it. Length alone would swallow it; punctuation alone would not,
   * because OCR reads a great many Sinhala full stops as commas.
   */

  /* Bullet glyphs, plus what OCR turns them into. A marker only counts at the
     start of a line, and only with whitespace and more text after it, so a
     Sinhala word is never mistaken for a list marker. */
  var BULLET_RE = /^([\u2022\u25CF\u25AA\u25E6\u25CB\u00B7\u00A9\u2023\u2043oO0*\u2013\u2014-])[\s.:;]+(?=\S)/;
  var HOLLOW_RE = /^[oO0\u25E6\u25CB]$/;      /* the sub-bullet ring */
  var ENDS_PUNCT = /[.,:;!?)\]}"'\u201d\u2019\u0964\u060C\u2013\u2014-]$/;
  var ENDS_SENTENCE = /[.!?:;\u0964,\u060C]["'\u201d\u2019)\]]*$/;
  var PAGE_RE = /^-{2,}\s*Page\s+(\d+)\s*-{2,}$/i;
  var HEADING_MAX = 48;                       /* absolute cap, characters */
  var HEADING_FRAC = 0.55;                    /* of the page's own measure */
  var FULL_LINE = 0.72;                       /* of the page's own measure */

  /* The measure this particular page was set to. Taken at the 90th percentile
     rather than the maximum so one runaway line cannot raise the bar above
     every real line. */
  function lineMeasure(lines) {
    var lengths = lines
      .map(function (l) { return l.trim(); })
      .filter(function (l) { return l && !PAGE_RE.test(l); })
      .map(function (l) { return l.length; })
      .sort(function (a, b) { return a - b; });
    if (!lengths.length) return 0;
    return lengths[Math.floor(0.9 * (lengths.length - 1))];
  }

  /* Blocks are {kind, level, text, tail}; kind is 'head'|'para'|'item'|'page'.
     `tail` is the last PHYSICAL line folded into the block -- the joining test
     asks about that line, not about the paragraph it has grown into. */
  function buildDocument(text) {
    var blocks = [];
    var lines = text.split('\n');
    var measure = lineMeasure(lines);
    var wrapAt = measure * FULL_LINE;
    /* Short enough to be a heading, measured against this page rather than a
       fixed number of characters: handwritten pages come back with far shorter
       lines than printed ones, and an absolute cap made every line a heading. */
    var headAt = Math.min(HEADING_MAX, measure * HEADING_FRAC);
    var listMarker = null;        /* marker class of the list being built */

    function last() { return blocks.length ? blocks[blocks.length - 1] : null; }

    lines.forEach(function (raw, i) {
      var line = raw.trim();
      if (!line) { listMarker = null; return; }

      var prev = last();

      var page = line.match(PAGE_RE);
      if (page) {
        blocks.push({ kind: 'page', text: page[1] });
        listMarker = null;
        return;
      }

      var bullet = line.match(BULLET_RE);
      if (bullet) {
        var marker = HOLLOW_RE.test(bullet[1]) ? 'ring' : 'disc';
        /* Nest only when this marker differs from the one the open list is
           already using. OCR often flattens both levels onto the same glyph,
           and inventing a hierarchy the text does not carry is worse than a
           flat list. */
        var level = (listMarker && marker !== listMarker) ? 1 : 0;
        if (!listMarker) listMarker = marker;
        var body = line.slice(bullet[0].length).trim();
        blocks.push({ kind: 'item', level: level, text: body, tail: body });
        return;
      }

      /* A continuation: the previous physical line ran to the measure and
         stopped mid-clause, so this line is the rest of it. */
      if (prev && (prev.kind === 'item' || prev.kind === 'para') &&
          prev.tail.length >= wrapAt && !ENDS_PUNCT.test(prev.tail)) {
        prev.text += ' ' + line;
        prev.tail = line;
        return;
      }

      listMarker = null;

      /* Short, unpunctuated, and more text follows: the shape every section
         title in a document has. */
      var next = (lines[i + 1] || '').trim();
      if (next && line.length <= headAt && !ENDS_SENTENCE.test(line)) {
        blocks.push({ kind: 'head', text: line, tail: line });
        return;
      }

      blocks.push({ kind: 'para', text: line, tail: line });
    });

    return blocks;
  }

  function renderDocument(text) {
    var frag = document.createDocumentFragment();
    var list = null;

    /* An empty panel reads as a broken app. Say what happened and what to try:
       the recogniser returning nothing is a real outcome, not a crash. */
    if (!text.trim()) {
      var note = document.createElement('div');
      note.className = 'doc__empty';
      var head = document.createElement('p');
      head.className = 'doc__emptyHead';
      head.textContent = 'No text was read from this file.';
      var body = document.createElement('p');
      body.textContent = 'The page was processed but every line came back blank. ' +
        'Try a sharper scan, crop away wide margins, or switch the layout control ' +
        'to Full page if this is a page rather than a single line.';
      note.appendChild(head);
      note.appendChild(body);
      resultDoc.textContent = '';
      resultDoc.appendChild(note);
      return;
    }

    buildDocument(text).forEach(function (block) {
      if (block.kind === 'item') {
        if (!list) {
          list = document.createElement('ul');
          list.className = 'doc__list';
          frag.appendChild(list);
        }
        var li = document.createElement('li');
        li.className = block.level ? 'doc__item doc__item--sub' : 'doc__item';
        li.textContent = block.text;        // textContent, never innerHTML
        list.appendChild(li);
        return;
      }

      list = null;

      if (block.kind === 'page') {
        var sep = document.createElement('div');
        sep.className = 'doc__page';
        sep.textContent = 'Page ' + block.text;
        frag.appendChild(sep);
        return;
      }

      var el = document.createElement(block.kind === 'head' ? 'h4' : 'p');
      el.className = block.kind === 'head' ? 'doc__head' : 'doc__para';
      el.textContent = block.text;
      frag.appendChild(el);
    });

    resultDoc.textContent = '';
    resultDoc.appendChild(frag);
  }

  /* A hard crop mid-glyph looks like a rendering fault. Fade the bottom edge
     while there is more text below it, and only then -- a permanent fade would
     dim the last line of a result that fits. */
  function updateClip() {
    var more = resultPaper.scrollHeight - resultPaper.clientHeight;
    var atEnd = resultPaper.scrollTop >= more - 2;
    resultPaper.classList.toggle('is-clipped', more > 2 && !atEnd);
  }

  resultPaper.addEventListener('scroll', updateClip);
  window.addEventListener('resize', updateClip);

  function setView(view) {
    var isRaw = view === 'raw';
    resultDoc.hidden = isRaw;
    resultRaw.hidden = !isRaw;
    resultPaper.scrollTop = 0;
    updateClip();
    [].forEach.call(viewToggle.querySelectorAll('.seg'), function (btn) {
      var on = btn.getAttribute('data-view') === view;
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-checked', on ? 'true' : 'false');
    });
  }

  viewToggle.addEventListener('click', function (e) {
    var btn = e.target.closest('.seg');
    if (btn) setView(btn.getAttribute('data-view'));
  });

  function showResult(data) {
    rawText = data.text;
    resultRaw.textContent = rawText;
    renderDocument(rawText);
    setView('doc');

    resultLabel.textContent = (data.file_type === 'pdf' && data.pages > 1)
      ? 'Extracted text \u00b7 ' + data.pages + ' pages'
      : 'Extracted text';

    var lines = data.text.split('\n').filter(function (l) { return l.trim(); }).length;
    var chips = [
      data.mode === 'handwritten' ? 'CRNN + CTC' : 'Tesseract 5 LSTM',
      data.text.length + ' characters',
      lines + (lines === 1 ? ' line' : ' lines')
    ];
    if (data.detail) chips.push(data.detail);

    resultMeta.textContent = '';
    chips.forEach(function (text) {
      var el = document.createElement('span');
      el.textContent = text;      // textContent, never innerHTML: model output
      resultMeta.appendChild(el);
    });

    result.hidden = false;
  }

  function showError(message) {
    errorText.textContent = message || 'Something went wrong.';
    errorBox.hidden = false;
  }

  /* ----------------------------------------------------------- actions --- */

  copyBtn.addEventListener('click', function () {
    navigator.clipboard.writeText(rawText).then(function () {
      copyLabel.textContent = 'Copied';
      setTimeout(function () { copyLabel.textContent = 'Copy'; }, 1500);
    });
  });

  downloadBtn.addEventListener('click', function () {
    var blob = new Blob([rawText], { type: 'text/plain;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = baseName + '-sinlens.txt';
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  });

  function reset() {
    stopTimer();
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    dropzone.hidden = false;
    work.hidden = true;
    result.hidden = true;
    errorBox.hidden = true;
    fileInput.value = '';
    window.dispatchEvent(new CustomEvent('sinlens:idle'));
  }

  resetBtn.addEventListener('click', reset);
  errorResetBtn.addEventListener('click', reset);

  setMode('printed');
})();
