const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const previewImg = document.getElementById('previewImg');
const status = document.getElementById('status');
const card = document.getElementById('card');
const result = document.getElementById('result');
const resultText = document.getElementById('resultText');
const copyBtn = document.getElementById('copyBtn');
const resetBtn = document.getElementById('resetBtn');
const errorBox = document.getElementById('error');
const errorText = document.getElementById('errorText');
const errorResetBtn = document.getElementById('errorResetBtn');
const modeBtnPrinted = document.getElementById('modeBtnPrinted');
const modeBtnHandwritten = document.getElementById('modeBtnHandwritten');
const modeHint = document.getElementById('modeHint');
const dropzoneSub = document.getElementById('dropzoneSub');

let currentMode = 'printed';

function setMode(mode) {
  currentMode = mode;
  modeBtnPrinted.classList.toggle('modeBtn--active', mode === 'printed');
  modeBtnHandwritten.classList.toggle('modeBtn--active', mode === 'handwritten');

  if (mode === 'handwritten') {
    modeHint.textContent = 'Upload a single line of handwritten Sinhala text (image only, no PDF).';
    dropzoneSub.textContent = 'or click to browse · JPG, PNG (single line)';
    fileInput.setAttribute('accept', 'image/*');
  } else {
    modeHint.textContent = 'Upload a printed Sinhala document image or PDF.';
    dropzoneSub.textContent = 'or click to browse · JPG, PNG, PDF';
    fileInput.setAttribute('accept', 'image/*,.pdf');
  }
}

modeBtnPrinted.addEventListener('click', () => setMode('printed'));
modeBtnHandwritten.addEventListener('click', () => setMode('handwritten'));

dropzone.addEventListener('click', () => fileInput.click());
dropzone.setAttribute('tabindex', '0');
dropzone.setAttribute('role', 'button');
dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') fileInput.click();
});

['dragenter', 'dragover'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, (e) => { e.preventDefault(); dropzone.classList.remove('dragover'); })
);
dropzone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  dropzone.hidden = true;
  result.hidden = true;
  errorBox.hidden = true;
  preview.hidden = false;
  status.textContent = 'Reading the page…';

  previewImg.src = URL.createObjectURL(file);

  const formData = new FormData();
  formData.append('image', file);
  formData.append('mode', currentMode);

  fetch('/extract', { method: 'POST', body: formData })
    .then(res => res.json())
    .then(data => {
      preview.hidden = true;
      if (data.error) {
        errorText.textContent = data.error;
        errorBox.hidden = false;
        return;
      }
      resultText.textContent = data.text;
        if (data.file_type === 'pdf' && data.pages > 1) {
            document.querySelector('.result__label').textContent =
                `Extracted text · ${data.pages} pages`;
        } else {
            document.querySelector('.result__label').textContent = 'Extracted text';
        }
        result.hidden = false;
    })
    .catch(() => {
      preview.hidden = true;
      errorText.textContent = 'Something went wrong while contacting the server.';
      errorBox.hidden = false;
    });
}

copyBtn.addEventListener('click', () => {
  navigator.clipboard.writeText(resultText.textContent).then(() => {
    const original = copyBtn.textContent;
    copyBtn.textContent = 'Copied';
    setTimeout(() => (copyBtn.textContent = original), 1500);
  });
});

function reset() {
  dropzone.hidden = false;
  preview.hidden = true;
  result.hidden = true;
  errorBox.hidden = true;
  fileInput.value = '';
}

resetBtn.addEventListener('click', reset);
errorResetBtn.addEventListener('click', reset);