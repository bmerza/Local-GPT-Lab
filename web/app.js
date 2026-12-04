const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = { pickerTarget: null, jobTimer: null, lastJob: null, polling: false };

function toast(message, error = false) {
  const node = document.createElement('div');
  node.className = `toast${error ? ' error' : ''}`;
  node.textContent = message;
  $('#toasts').append(node);
  setTimeout(() => node.remove(), 4600);
}

async function api(path, body) {
  const response = await fetch(path, body ? {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  } : {});
  const payload = await response.json();
  if (!response.ok || !payload.ok) throw new Error(payload.error || `Request failed (${response.status})`);
  return payload;
}

function humanBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

async function refreshStatus() {
  $('#device-label').textContent = 'Verific…';
  try {
    const { environment } = await api('/api/status');
    $('#device-label').textContent = `${environment.device.toUpperCase()} · Python ${environment.python}`;
    $('#device-dot').style.background = environment.mps_available || environment.cuda_available ? 'var(--green)' : 'var(--amber)';
    $('#console-device').textContent = environment.device.toUpperCase();
    updateModelSummary();
    if (environment.mps_available) $('#device').value = 'mps';
  } catch (error) {
    $('#device-label').textContent = 'Runtime indisponibil';
    $('#device-dot').style.background = 'var(--red)';
    toast(error.message, true);
  }
}

async function refreshDatasetSummary() {
  try {
    const { files } = await api('/api/files?path=data/processed');
    const manifest = files.find((file) => file.name === 'manifest.json');
    const summary = $('#dataset-summary');
    if (!manifest) {
      summary.innerHTML = '<span class="tiny-dot" style="background:var(--amber)"></span><span>Datasetul nu este pregătit. Alege un fișier sursă mai sus.</span>';
      $('#data-status').textContent = 'NECONFIGURAT';
      $('#data-status').className = 'status-tag neutral';
      $('#metric-tokens').textContent = '—';
      return;
    }
    const response = await fetch('/api/manifest');
    if (!response.ok) throw new Error('Manifest indisponibil');
    const data = await response.json();
    summary.innerHTML = `<span class="tiny-dot"></span><span>${data.train_documents} train docs · ${data.validation_documents} validation docs · ${Number(data.train_tokens + data.validation_tokens).toLocaleString()} byte tokens</span>`;
    $('#data-status').textContent = 'READY';
    $('#data-status').className = 'status-tag success';
    $('#metric-tokens').textContent = Number(data.train_tokens + data.validation_tokens).toLocaleString();
    $('#metric-tokens').nextElementSibling.textContent = `${data.train_documents} train · ${data.validation_documents} validation docs`;
  } catch {
    $('#dataset-summary').innerHTML = '<span class="tiny-dot" style="background:var(--amber)"></span><span>Pregătește datele pentru a citi sumarul.</span>';
  }
}

async function updateModelSummary() {
  try {
    const result = await api('/api/model-info?size=' + encodeURIComponent($('#model-size').value));
    $('#metric-params').textContent = `${(result.parameters / 1e6).toFixed(result.parameters < 1e6 ? 2 : 1)}M`;
    $('#metric-params').nextElementSibling.textContent = `${result.label} · ${result.config.n_layer} layers · width ${result.config.n_embd}`;
  } catch (error) { toast(error.message, true); }
}

async function openPicker(target, filter) {
  state.pickerTarget = target;
  state.pickerFilter = filter;
  await loadPickerDirectory('');
  $('#file-dialog').showModal();
}

async function loadPickerDirectory(path) {
  try {
    const listing = await api(`/api/files?path=${encodeURIComponent(path)}`);
    $('#file-breadcrumb').textContent = `workspace / ${listing.path || ''}`;
    const items = [
      ...(listing.path ? [{ name: '..', path: listing.path.split('/').slice(0, -1).join('/'), kind: 'parent' }] : []),
      ...listing.directories.map((item) => ({ ...item, kind: 'directory' })),
      ...listing.files.filter((item) => state.pickerFilter.includes(item.kind)).map((item) => ({ ...item, kind: 'file' })),
    ];
    const container = $('#file-list');
    container.replaceChildren();
    if (!items.length) {
      const empty = document.createElement('div');
      empty.className = 'dataset-summary'; empty.textContent = 'Nu există fișiere compatibile în acest folder.';
      container.append(empty); return;
    }
    for (const item of items) {
      const button = document.createElement('button');
      button.type = 'button'; button.className = 'file-entry';
      const icon = document.createElement('span'); icon.className = 'file-type'; icon.textContent = item.kind === 'directory' || item.kind === 'parent' ? '▣' : '▤';
      const name = document.createElement('span'); name.textContent = item.name;
      const meta = document.createElement('small'); meta.textContent = item.bytes == null ? (item.kind === 'directory' ? 'FOLDER' : '') : humanBytes(item.bytes);
      button.append(icon, name, meta);
      button.addEventListener('click', () => {
        if (item.kind === 'directory' || item.kind === 'parent') loadPickerDirectory(item.path);
        else { $(state.pickerTarget).value = item.path; $('#file-dialog').close(); }
      });
      container.append(button);
    }
  } catch (error) { toast(error.message, true); }
}

async function startJob(route, body, label, onComplete = null) {
  if (state.polling) { toast('Așteaptă finalizarea operației active.', true); return; }
  try {
    const { job_id } = await api(route, body);
    state.lastJob = job_id;
    state.polling = true;
    toast(`${label} a pornit.`);
    await pollJob(job_id, label, onComplete);
  } catch (error) { state.polling = false; toast(error.message, true); }
}

async function pollJob(jobId, label, onComplete) {
  const started = Date.now();
  while (Date.now() - started < 6 * 60 * 60 * 1000) {
    const result = await api(`/api/jobs/${jobId}`);
    const job = result.job;
    updateJobUI(job, label);
    if (['passed', 'failed'].includes(job.status)) {
      state.polling = false;
      if (onComplete) onComplete(job);
      if (job.status === 'passed') toast(`${label}: terminat cu succes.`);
      else toast(`${label}: a eșuat. Consultă output-ul pentru detalii.`, true);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, 900));
  }
  state.polling = false;
  toast(`${label}: timeout la citirea progresului. Verifică procesul în terminal.`, true);
}

function updateJobUI(job, label) {
  const lines = job.output || (job.status === 'queued' ? 'Waiting for the local Python process…' : 'Process started…');
  if (job.kind === 'train') {
    $('#train-output').textContent = lines;
    $('#train-status').textContent = job.status.toUpperCase();
    $('#train-status').className = `status-tag ${job.status === 'running' || job.status === 'queued' ? 'running' : job.status === 'failed' ? 'failed' : 'success'}`;
    const stepMatch = [...lines.matchAll(/"step"\s*:\s*(\d+)/g)].pop();
    const trainMatch = [...lines.matchAll(/"train_loss"\s*:\s*([\d.]+)/g)].pop();
    const valMatch = [...lines.matchAll(/"validation_loss"\s*:\s*([\d.]+)/g)].pop();
    const progress = job.progress;
    if (progress) {
      $('#metric-step').textContent = Number(progress.step).toLocaleString();
      $('#progress-fill').style.width = `${progress.percent}%`;
      $('#progress-percent').textContent = `${progress.percent}%`;
      $('#console-step-time').textContent = progress.seconds_per_step ? `${progress.seconds_per_step.toFixed(2)}s` : '—';
      $('#console-elapsed').textContent = progress.elapsed_seconds ? formatDuration(progress.elapsed_seconds) : '—';
      $('#console-eta').textContent = progress.remaining_seconds == null ? 'estimating' : formatDuration(progress.remaining_seconds);
      if (progress.train_loss != null) $('#console-train-loss').textContent = progress.train_loss.toFixed(4);
      if (progress.validation_loss != null) $('#console-val-loss').textContent = progress.validation_loss.toFixed(4);
      if (progress.train_step_loss != null) $('#console-train-loss').textContent = progress.train_step_loss.toFixed(4);
    }
    if (!progress && stepMatch) $('#metric-step').textContent = Number(stepMatch[1]).toLocaleString();
    if (!progress && trainMatch) $('#console-train-loss').textContent = Number(trainMatch[1]).toFixed(4);
    if (!progress && valMatch) $('#console-val-loss').textContent = Number(valMatch[1]).toFixed(4);
    $('#metric-checkpoint').textContent = `Checkpoint: ${$('#run-output').value}/latest.pt`;
    const step = Number(progress?.step || stepMatch?.[1] || 0);
    const target = Number(progress?.total_steps || $('#steps').value || 1);
    const percent = job.status === 'passed' ? 100 : Math.min(99, Math.round(step / target * 100));
    $('#progress-fill').style.width = `${percent}%`;
    $('#progress-percent').textContent = `${percent}%`;
    $('#progress-label').textContent = job.status === 'passed' ? 'Run complete' : `Training · ${label}`;
  } else if (job.kind === 'generation') {
    $('#generation-output').textContent = job.status === 'passed' ? (lines.trim().split('\n').slice(-1)[0] || 'Generare fără text.') : lines;
  } else if (job.kind === 'tests') {
    $('#test-output').textContent = lines;
    $('#test-output').classList.remove('hidden');
    const passed = job.status === 'passed';
    for (const name of ['model','data','checkpoint']) {
      $(`#test-${name}-icon`).textContent = passed ? '✓' : job.status === 'failed' ? '×' : '…';
      $(`#test-${name}-icon`).className = `test-indicator ${passed ? 'pass' : job.status === 'failed' ? 'fail' : ''}`;
      $(`#test-${name}-result`).textContent = passed ? 'PASS' : job.status === 'failed' ? 'FAIL' : job.status.toUpperCase();
      $(`#test-${name}-result`).className = `test-result ${passed ? 'pass' : job.status === 'failed' ? 'fail' : ''}`;
    }
    if (passed) { $('#metric-tests').textContent = 'PASS'; $('#metric-tests-note').textContent = lines.match(/\d+ passed/)?.[0] || 'All tests completed'; }
    else if (job.status === 'failed') { $('#metric-tests').textContent = 'FAIL'; $('#metric-tests-note').textContent = 'Consultă output-ul testelor'; }
  } else if (job.kind === 'validation') {
    const match = lines.match(/"validation_loss"\s*:\s*([\d.]+)/);
    if (match) $('#validation-summary').textContent = `Validation loss: ${Number(match[1]).toFixed(4)}`;
    else if (job.status === 'failed') $('#validation-summary').textContent = 'Validarea a eșuat — vezi output';
  } else if (job.kind === 'prepare') {
    $('#test-output').textContent = lines;
    $('#test-output').classList.remove('hidden');
    if (job.status === 'passed') refreshDatasetSummary();
  }
}

function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '—';
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const minutes = Math.floor(total / 60);
  if (minutes < 60) return `${minutes}m ${total % 60}s`;
  return `${Math.floor(minutes / 60)}h ${minutes % 60}m`;
}

function readDataConfig() {
  const fraction = Number($('#validation-fraction').value);
  if (!(fraction > 0 && fraction < 1)) throw new Error('Validation fraction trebuie să fie între 0 și 1.');
  return { input: $('#input-path').value, output_dir: 'data/processed', validation_fraction: fraction, seed: Number($('#data-seed').value) };
}

function readTrainConfig(resume = false) {
  return {
    data_dir: 'data/processed', output_dir: $('#run-output').value,
    size: $('#model-size').value, steps: Number($('#steps').value), batch_size: Number($('#batch-size').value),
    learning_rate: Number($('#learning-rate').value), eval_interval: Number($('#eval-interval').value),
    eval_batches: Number($('#eval-batches').value), device: $('#device').value, seed: Number($('#train-seed').value),
    log_dir: 'runs/web', resume: resume ? $('#resume-checkpoint').value : '',
  };
}

async function init() {
  $('#clock-label').textContent = new Intl.DateTimeFormat('ro-RO', { dateStyle: 'medium' }).format(new Date());
  await Promise.all([refreshStatus(), refreshDatasetSummary()]);
  $('#refresh-status').addEventListener('click', refreshStatus);
  $('#refresh-files').addEventListener('click', refreshDatasetSummary);
  $('#browse-input').addEventListener('click', () => openPicker('#input-path', ['.jsonl','.ndjson','.txt','.text']));
  $('#browse-checkpoint').addEventListener('click', () => openPicker('#resume-checkpoint', ['.pt','.pth']));
  $('#browse-generation').addEventListener('click', () => openPicker('#generation-checkpoint', ['.pt','.pth']));
  $('#close-dialog').addEventListener('click', () => $('#file-dialog').close());
  $('#cancel-dialog').addEventListener('click', () => $('#file-dialog').close());
  $('#prepare-data').addEventListener('click', () => {
    try { startJob('/api/prepare', readDataConfig(), 'Pregătire dataset', () => refreshDatasetSummary()); }
    catch (error) { toast(error.message, true); }
  });
  $('#start-training').addEventListener('click', () => startJob('/api/train', readTrainConfig(false), 'Training'));
  $('#resume-training').addEventListener('click', () => {
    if (!$('#resume-checkpoint').value) { toast('Selectează un checkpoint pentru resume.', true); return; }
    startJob('/api/train', readTrainConfig(true), 'Resume training');
  });
  $('#run-tests').addEventListener('click', () => startJob('/api/test', { pattern: 'all' }, 'Test suite', (job) => {
    if (job.status === 'passed') { $('#metric-tests').textContent = 'PASS'; $('#metric-tests-note').textContent = job.output.match(/\d+ passed/)?.[0] || 'All tests completed'; }
  }));
  $$('[data-action="test"]').forEach((button) => button.addEventListener('click', () => $('#run-tests').click()));
  $('#run-validation').addEventListener('click', () => startJob('/api/validate', {
    checkpoint: $('#generation-checkpoint').value, data_dir: 'data/processed', batch_size: 1,
    batches: 10, device: $('#device').value,
  }, 'Validare checkpoint'));
  $('#generate').addEventListener('click', () => startJob('/api/generate', {
    checkpoint: $('#generation-checkpoint').value, prompt: $('#prompt').value, tokens: Number($('#tokens').value),
    temperature: Number($('#temperature').value), top_k: Number($('#top-k').value), device: $('#device').value,
  }, 'Generare'));
  $('#copy-output').addEventListener('click', async () => {
    try { await navigator.clipboard.writeText($('#generation-output').textContent); toast('Text copiat.'); }
    catch { toast('Clipboard-ul nu este disponibil.', true); }
  });
  $('#model-size').addEventListener('change', () => {
    if ($('#model-size').value === 'gpt50m' && Number($('#batch-size').value) > 1) $('#batch-size').value = 1;
    updateModelSummary();
  });
}

document.addEventListener('DOMContentLoaded', init);
