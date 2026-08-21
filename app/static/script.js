const $ = (id) => document.getElementById(id);

const dropzone = $('dropzone');
const fileInput = $('fileInput');
const preview = $('preview');
const previewImg = $('previewImg');
const previewPdf = $('previewPdf');
const previewPdfName = $('previewPdfName');
const statusEl = $('status');
const timer = $('timer');
const result = $('result');
const resultText = $('resultText');
const resultLabel = $('resultLabel');
const resultMeta = $('resultMeta');
const copyBtn = $('copyBtn');
const downloadBtn = $('downloadBtn');
const resetBtn = $('resetBtn');
const errorBox = $('error');
const errorText = $('errorText');
const errorResetBtn = $('errorResetBtn');
const modeBtnPrinted = $('modeBtnPrinted');
const modeBtnHandwritten = $('modeBtnHandwritten');
const modeHint = $('modeHint');
const dropzoneSub = $('dropzoneSub');
const layoutRow = $('layoutRow');
const layoutToggle = $('layoutToggle');
const layoutNote = $('layoutNote');
const themeBtn = $('themeBtn');

let currentMode = 'printed';
let currentLayout = 'auto';
let lastFileName = 'sinlens';
let tick = null;
let objectUrl = null;

/* ------------------------------------------------------------- theme --- */

themeBtn.addEventListener('click', () => {
  const root = document.documentElement;
  const dark = root.getAttribute('data-theme')
    ? root.getAttribute('data-theme') === 'dark'
    : window.matchMedia('(prefers-color-scheme: dark)').matches;
  const next = dark ? 'light' : 'dark';
  root.setAttribute('data-theme', next);
  try { localStorage.setItem('sinlens-theme', next); } catch (e) {}
});

/* -------------------------------------------------------------- mode --- */

const LAYOUT_NOTES = {
  auto: 'Detects whether the upload is one cropped line or a whole page.',
  line: 'Treats the image as a single pre-cropped line of text.',
  page: 'Deskews the page, finds every line, and reads them top to bottom.'
};

function setMode(mode) {
  currentMode = mode;
  const handwritten = mode === 'handwritten';

  modeBtnPrinted.classList.toggle('modeBtn--active', !handwritten);
  modeBtnHandwritten.classList.toggle('modeBtn--active', handwritten);
  modeBtnPrinted.setAttribute('aria-selected', String(!handwritten));
  modeBtnHandwritten.setAttribute('aria-selected', String(handwritten));

  layoutRow.hidden = !handwritten;

  if (handwritten) {
    modeHint.textContent = 'Upload handwritten Sinhala — a cropped line, a full page, or a PDF.';
    dropzoneSub.textContent = 'or click to browse · JPG, PNG, PDF';
  } else {
    modeHint.textContent = 'Upload a printed Sinhala document image or PDF.';
    dropzoneSub.textContent = 'or click to browse · JPG, PNG, PDF';
  }
  fileInput.setAttribute('accept', 'image/*,.pdf');
}

modeBtnPrinted.addEventListener('click', () => setMode('printed'));
modeBtnHandwritten.addEventListener('click', () => setMode('handwritten'));

layoutToggle.addEventListener('click', (e) => {
  const btn = e.target.closest('.seg');
  if (!btn) return;
  currentLayout = btn.dataset.layout;
  layoutToggle.querySelectorAll('.seg').forEach((b) => {
    const on = b === btn;
    b.classList.toggle('seg--active', on);
    b.setAttribute('aria-checked', String(on));
  });
  layoutNote.textContent = LAYOUT_NOTES[currentLayout];
});

/* ---------------------------------------------------------- dropzone --- */

dropzone.setAttribute('tabindex', '0');
dropzone.setAttribute('role', 'button');
dropzone.addEventListener('click', () => fileInput.click());
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileInput.click(); }
});

['dragenter', 'dragover'].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); })
);
dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

/* ----------------------------------------------------------- request --- */

function startTimer() {
  const began = Date.now();
  timer.textContent = '0.0s';
  tick = setInterval(() => {
    timer.textContent = ((Date.now() - began) / 1000).toFixed(1) + 's';
  }, 100);
}

function stopTimer() {
  if (tick) { clearInterval(tick); tick = null; }
}

function handleFile(file) {
  const isPdf = /\.pdf$/i.test(file.name);
  lastFileName = file.name.replace(/\.[^.]+$/, '') || 'sinlens';

  dropzone.hidden = true;
  result.hidden = true;
  errorBox.hidden = true;
  preview.hidden = false;

  // A handwritten page is one CRNN pass per line and runs on CPU here, so it
  // is much slower than the printed path. Say so rather than looking hung.
  statusEl.textContent = currentMode === 'handwritten' && (isPdf || currentLayout !== 'line')
    ? 'Finding the lines, then reading each one…'
    : 'Reading the page…';
  startTimer();

  if (objectUrl) URL.revokeObjectURL(objectUrl);
  if (isPdf) {
    previewImg.hidden = true;
    previewPdf.hidden = false;
    previewPdfName.textContent = file.name;
    objectUrl = null;
  } else {
    previewPdf.hidden = true;
    previewImg.hidden = false;
    objectUrl = URL.createObjectURL(file);
    previewImg.src = objectUrl;
  }

  const formData = new FormData();
  formData.append('image', file);
  formData.append('mode', currentMode);
  formData.append('layout', currentLayout);

  fetch('/extract', { method: 'POST', body: formData })
    .then((res) => res.json())
    .then((data) => {
      stopTimer();
      preview.hidden = true;
      if (data.error) {
        errorText.textContent = data.error;
        errorBox.hidden = false;
        return;
      }
      showResult(data);
    })
    .catch(() => {
      stopTimer();
      preview.hidden = true;
      errorText.textContent = 'Something went wrong while contacting the server.';
      errorBox.hidden = false;
    });
}

function showResult(data) {
  resultText.textContent = data.text;

  resultLabel.textContent = data.file_type === 'pdf' && data.pages > 1
    ? `Extracted text · ${data.pages} pages`
    : 'Extracted text';

  const lines = data.text.split('\n').filter((l) => l.trim()).length;
  const chips = [
    data.mode === 'handwritten' ? 'CRNN + CTC' : 'Tesseract LSTM',
    `${data.text.length} characters`,
    `${lines} ${lines === 1 ? 'line' : 'lines'}`
  ];
  if (data.detail) chips.push(data.detail);

  resultMeta.innerHTML = '';
  chips.forEach((text) => {
    const el = document.createElement('span');
    el.textContent = text;      // textContent, never innerHTML: this is model output
    resultMeta.appendChild(el);
  });

  result.hidden = false;
}

/* ----------------------------------------------------------- actions --- */

copyBtn.addEventListener('click', () => {
  navigator.clipboard.writeText(resultText.textContent).then(() => {
    copyBtn.textContent = 'Copied';
    setTimeout(() => (copyBtn.textContent = 'Copy'), 1500);
  });
});

downloadBtn.addEventListener('click', () => {
  const blob = new Blob([resultText.textContent], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${lastFileName}-sinlens.txt`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
});

function reset() {
  stopTimer();
  if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
  dropzone.hidden = false;
  preview.hidden = true;
  result.hidden = true;
  errorBox.hidden = true;
  timer.textContent = '';
  fileInput.value = '';
}

resetBtn.addEventListener('click', reset);
errorResetBtn.addEventListener('click', reset);

setMode('printed');
