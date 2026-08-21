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
  var result = $('result'), resultText = $('resultText');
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

  function showResult(data) {
    resultText.textContent = data.text;

    resultLabel.textContent = (data.file_type === 'pdf' && data.pages > 1)
      ? 'Extracted text · ' + data.pages + ' pages'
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
    navigator.clipboard.writeText(resultText.textContent).then(function () {
      copyLabel.textContent = 'Copied';
      setTimeout(function () { copyLabel.textContent = 'Copy'; }, 1500);
    });
  });

  downloadBtn.addEventListener('click', function () {
    var blob = new Blob([resultText.textContent], { type: 'text/plain;charset=utf-8' });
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
