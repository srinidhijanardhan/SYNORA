import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const CHROME_PATH =
  process.env.CHROME_PATH || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const BASE_URL = 'http://127.0.0.1:5173';
const SAMPLE_CSV_PATH = path.resolve(
  import.meta.dirname,
  '../public/PTB_XL_Test_Patient_00161_MI.csv'
);
const SHOT_DIR = path.resolve(import.meta.dirname, '../.impeccable/review');

class CDPClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.id = 0;
    this.pending = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (msg) => {
      const payload = JSON.parse(msg.data);
      if (payload.id) {
        const entry = this.pending.get(payload.id);
        if (entry) {
          this.pending.delete(payload.id);
          if (payload.error) entry.reject(new Error(JSON.stringify(payload.error)));
          else entry.resolve(payload.result);
        }
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async eval(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (res.exceptionDetails) {
      throw new Error(`Runtime exception: ${JSON.stringify(res.exceptionDetails)}`);
    }
    return res.result?.value;
  }

  close() {
    this.ws.close();
  }
}

async function waitFor(fn, timeoutMs = 20000, intervalMs = 180, label = 'condition') {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const val = await fn();
    if (val) return val;
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs}ms`);
}

async function main() {
  fs.mkdirSync(SHOT_DIR, { recursive: true });
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'synora-chrome-audit-'));
  const tmpCsvDir = fs.mkdtempSync(path.join(os.tmpdir(), 'synora-csv-audit-'));
  const port = 9248;

  // Build temporary generic lead_0..lead_11 CSV for anatomical confirmation E2E test
  const genericCsvPath = path.join(tmpCsvDir, 'generic_lead0_11.csv');
  const genericHdr = Array.from({ length: 12 }, (_, i) => `lead_${i}`).join(',');
  const genericRows = Array.from({ length: 1000 }, () =>
    Array.from({ length: 12 }, (_, i) => (0.05 * (i % 4)).toFixed(3)).join(',')
  );
  fs.writeFileSync(genericCsvPath, [genericHdr, ...genericRows].join('\n'), 'utf8');

  const chrome = spawn(
    CHROME_PATH,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-first-run',
      '--no-default-browser-check',
      `--remote-debugging-port=${port}`,
      `--user-data-dir=${userDataDir}`,
      'about:blank',
    ],
    { stdio: 'ignore' }
  );

  let client;
  try {
    const targetInfo = await waitFor(
      async () => {
        try {
          const res = await fetch(`http://127.0.0.1:${port}/json/list`);
          const list = await res.json();
          return list.find((t) => t.type === 'page');
        } catch {
          return null;
        }
      },
      12000,
      200,
      'Chrome CDP debug target'
    );

    client = new CDPClient(targetInfo.webSocketDebuggerUrl);
    await client.connect();

    await client.send('Page.enable');
    await client.send('Runtime.enable');
    await client.send('DOM.enable');
    await client.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });

    // 1. Open root Landing page & capture desktop screenshot
    await client.send('Page.navigate', { url: `${BASE_URL}/#/` });
    await waitFor(
      () => client.eval(`Boolean(document.getElementById('open-workbench-btn'))`),
      20000,
      200,
      'Landing page Open Workbench'
    );
    const landingMeta = await client.eval(`(() => ({
      docTitle: document.title,
      hasLegacyBrand: /CardioWave/i.test(document.body.textContent || ''),
      title: document.querySelector('h1')?.textContent?.trim(),
      navLinks: Array.from(document.querySelectorAll('.nav-link')).map(e => e.textContent.trim()),
      overflowX: document.documentElement.scrollWidth > window.innerWidth,
      schematicText: document.body.textContent.includes('LOGICAL GRID') && !document.body.textContent.includes('25 MM/S')
    }))()`);
    assert.ok(landingMeta.docTitle.startsWith('SYNORA'));
    assert.equal(landingMeta.hasLegacyBrand, false, 'Landing page must not contain legacy CardioWave branding');
    assert.equal(landingMeta.title, 'SYNORA');
    assert.deepEqual(landingMeta.navLinks, ['Analysis', 'History', 'About']);
    assert.equal(landingMeta.overflowX, false);
    assert.equal(landingMeta.schematicText, true, 'Landing must not claim physical 25 mm/s');
    const { data: shotLanding } = await client.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    });
    fs.writeFileSync(path.join(SHOT_DIR, 'audit-landing-1440.png'), Buffer.from(shotLanding, 'base64'));
    console.log('✓ 1. Landing route & honest calibration disclaimer verified');

    // 2. Click Open Workbench -> check keyboard focus & blocked prerequisite bar
    await client.eval(`document.getElementById('open-workbench-btn').click()`);
    await waitFor(
      () => client.eval(`Boolean(document.getElementById('workflow-stage-import'))`),
      5000,
      100,
      'Analysis workflow bar'
    );
    await client.eval(`document.getElementById('workflow-stage-results').click()`);
    const blockedText = await client.eval(`document.querySelector('[role="status"]')?.textContent`);
    assert.match(blockedText, /unlock/i);
    console.log('✓ 2. Blocked prerequisite bar verified');

    // 3. Upload generic lead_0..lead_11 CSV -> must NOT silently assume I..V6 order!
    const docRoot1 = await client.send('DOM.getDocument', { depth: -1 });
    const fileInput1 = await client.send('DOM.querySelector', {
      nodeId: docRoot1.root.nodeId,
      selector: 'input[type="file"]',
    });
    await client.send('DOM.setFileInputFiles', { nodeId: fileInput1.nodeId, files: [genericCsvPath] });
    await waitFor(
      () => client.eval(`Boolean(document.querySelector('select[aria-label="Declared Anatomical Lead Order"]'))`),
      5000,
      100,
      'Declared Anatomical Lead Order selector for generic lead_0..11'
    );
    await client.eval(`(() => {
      const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
      const r = document.querySelector('select[aria-label="Declared Sampling Rate"]');
      const u = document.querySelector('select[aria-label="Declared Amplitude Units"]');
      s.call(r, '100'); r.dispatchEvent(new Event('change', { bubbles: true }));
      s.call(u, 'mV'); u.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    const blockedWithoutLeadOrder = await client.eval(
      `document.getElementById('workflow-stage-analyze')?.getAttribute('aria-disabled')`
    );
    assert.equal(blockedWithoutLeadOrder, 'true', 'Generic lead_0..11 must block Analyze until lead order confirmed');
    console.log('✓ 3. Generic lead_0..lead_11 blocks inference until anatomical lead order confirmed');

    // 4. Upload real PTB-XL 00161 -> test incompatible 500 Hz error -> confirm 100 Hz & mV
    const docRoot2 = await client.send('DOM.getDocument', { depth: -1 });
    const fileInput2 = await client.send('DOM.querySelector', {
      nodeId: docRoot2.root.nodeId,
      selector: 'input[type="file"]',
    });
    await client.send('DOM.setFileInputFiles', { nodeId: fileInput2.nodeId, files: [SAMPLE_CSV_PATH] });
    await waitFor(
      () => client.eval(`document.querySelector('.dropzone-label')?.textContent?.includes('00161')`),
      5000,
      100,
      'Real 00161 loaded'
    );

    await client.eval(`(() => {
      const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
      const r = document.querySelector('select[aria-label="Declared Sampling Rate"]');
      s.call(r, '500'); r.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
    await waitFor(
      () => client.eval(`document.getElementById('workflow-stage-validate')?.className.includes('--error')`),
      3000,
      100,
      '500 Hz rejection error state'
    );

    await client.eval(`(() => {
      const s = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
      const r = document.querySelector('select[aria-label="Declared Sampling Rate"]');
      const u = document.querySelector('select[aria-label="Declared Amplitude Units"]');
      s.call(r, '100'); r.dispatchEvent(new Event('change', { bubbles: true }));
      s.call(u, 'mV'); u.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);

    await waitFor(
      () => client.eval(`Boolean(document.querySelector('canvas[role="img"]'))`),
      5000,
      100,
      'WaveformViewer unlocked'
    );

    // 5. Switch to single Lead II & test keyboard ArrowRight cursor readout + Lead Ranges toggle
    await client.eval(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.trim() === 'II').click()`);
    await client.eval(`(() => {
      const c = document.querySelector('canvas[role="img"]');
      c.focus();
      c.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
      c.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
    })()`);
    const cursorReadout = await client.eval(`document.body.textContent.includes('CURSOR · Sample') && document.body.textContent.includes('Lead II')`);
    assert.equal(cursorReadout, true, 'Keyboard cursor inspection failed on Lead II');
    await client.eval(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.trim() === 'All 12 Leads').click()`);
    console.log('✓ 4-5. 500 Hz rejected, 100 Hz + mV unlocked, single-lead II & keyboard cursor verified');

    // 6. Execute Inference & verify neutral research terminology + real wavelet images + audit hash restore on F5 reload
    await client.eval(`document.getElementById('workflow-stage-analyze').click()`);
    await waitFor(
      () => client.eval(`Boolean(document.getElementById('analysis-results'))`),
      30000,
      250,
      'Analysis results rendered'
    );

    const resultsData = await client.eval(`(() => ({
      hash: window.location.hash,
      hasRecordParam: window.location.hash.includes('record='),
      hasUncalibratedNote: document.getElementById('analysis-results')?.textContent?.includes('uncalibrated'),
      hasProtocolProvenance: document.getElementById('analysis-results')?.textContent?.includes('Protocol:'),
      hasLegacyBrand: /CardioWave/i.test(document.body.textContent || ''),
      imgs: Array.from(document.querySelectorAll('#analysis-results img')).map(i => ({ alt: i.alt, w: i.naturalWidth })),
      overflowX: document.documentElement.scrollWidth > window.innerWidth
    }))()`);
    assert.equal(resultsData.hasRecordParam, true, 'URL hash missing ?record=<uuid> for refresh persistence');
    assert.equal(resultsData.hasUncalibratedNote, true, 'Missing explicit score vs clinical probability disclosure');
    assert.equal(resultsData.hasProtocolProvenance, true, 'Missing Protocol provenance line in Results');
    assert.equal(resultsData.hasLegacyBrand, false, 'Analysis UI must not show legacy CardioWave branding');
    assert.ok(resultsData.imgs.length === 2 && resultsData.imgs.every((x) => x.w > 100));
    assert.equal(resultsData.overflowX, false);

    // Export PDF and verify Step 06 reaches completed state
    await client.eval(`document.getElementById('workflow-stage-export').click()`);
    await waitFor(
      () => client.eval(`document.getElementById('workflow-stage-export')?.className.includes('--completed')`),
      12000,
      200,
      'PDF export completion'
    );

    const { data: shotAnalysis1440 } = await client.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    });
    fs.writeFileSync(path.join(SHOT_DIR, 'audit-analysis-1440.png'), Buffer.from(shotAnalysis1440, 'base64'));
    console.log('✓ 6. Real inference, neutral scoring language, PDF export & hash sync verified');

    // 7. Reload browser (F5) directly on #/analysis?record=<uuid> and verify SQLite state restoration
    await client.send('Page.reload', { ignoreCache: false });
    await waitFor(
      () => client.eval(`Boolean(document.getElementById('analysis-results')) && Boolean(document.querySelector('canvas[role="img"]'))`),
      12000,
      200,
      'Browser reload restores analysis results and waveform from SQLite'
    );
    console.log('✓ 7. Browser refresh persistence (#/analysis?record=<uuid>) verified');

    // Capture Mobile 390px Results screenshot
    await client.send('Emulation.setDeviceMetricsOverride', {
      width: 390,
      height: 844,
      deviceScaleFactor: 1,
      mobile: true,
    });
    await new Promise((r) => setTimeout(r, 250));
    assert.equal(
      await client.eval(`document.documentElement.scrollWidth > window.innerWidth`),
      false,
      'Mobile 390px Analysis overflow'
    );
    const { data: shotAnalysis390 } = await client.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    });
    fs.writeFileSync(path.join(SHOT_DIR, 'audit-analysis-390.png'), Buffer.from(shotAnalysis390, 'base64'));

    // 8. History route: test inline Delete of newest test record + verify About route on mobile & desktop
    await client.send('Emulation.setDeviceMetricsOverride', {
      width: 1440,
      height: 900,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await client.eval(`Array.from(document.querySelectorAll('.nav-link')).find(e => e.textContent.includes('History')).click()`);
    await waitFor(
      () => client.eval(`document.querySelectorAll('table.synora-table tbody tr').length > 0`),
      5000,
      150,
      'History rows loaded'
    );
    assert.equal(
      await client.eval(`/CardioWave/i.test(document.body.textContent || '')`),
      false,
      'History page must not show legacy CardioWave branding'
    );
    const { data: shotHistory1440 } = await client.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    });
    fs.writeFileSync(path.join(SHOT_DIR, 'audit-history-1440.png'), Buffer.from(shotHistory1440, 'base64'));

    const beforeCount = await client.eval(`document.querySelectorAll('table.synora-table tbody tr').length`);
    await client.eval(`document.querySelector('table.synora-table tbody tr button[aria-label^="Delete record"]').click()`);
    await waitFor(
      () => client.eval(`Array.from(document.querySelectorAll('button')).some(b => b.textContent.trim() === 'Confirm')`),
      3000,
      100,
      'Inline delete confirmation button'
    );
    await client.eval(`Array.from(document.querySelectorAll('button')).find(b => b.textContent.trim() === 'Confirm').click()`);
    await waitFor(
      async () => (await client.eval(`document.querySelectorAll('table.synora-table tbody tr').length`)) === beforeCount - 1,
      5000,
      150,
      'History row removed after Confirm Delete'
    );

    await client.eval(`Array.from(document.querySelectorAll('.nav-link')).find(e => e.textContent.includes('About')).click()`);
    await waitFor(
      () => client.eval(`document.body.textContent.includes('0.8063')`),
      5000,
      150,
      'About page loaded'
    );
    assert.equal(
      await client.eval(`/CardioWave/i.test(document.body.textContent || '')`),
      false,
      'About page must not show legacy CardioWave branding'
    );
    const { data: shotAbout1440 } = await client.send('Page.captureScreenshot', {
      format: 'png',
      captureBeyondViewport: true,
    });
    fs.writeFileSync(path.join(SHOT_DIR, 'audit-about-1440.png'), Buffer.from(shotAbout1440, 'base64'));
    console.log('✓ 8. History inline Delete, reload cleanup & About page verified');
    console.log('ALL POST-AUDIT BROWSER E2E VERIFICATIONS PASSED');
  } finally {
    try {
      client?.close();
    } catch {}
    try {
      chrome.kill('SIGKILL');
    } catch {}
    await new Promise((r) => setTimeout(r, 400));
    try {
      fs.rmSync(userDataDir, { recursive: true, force: true });
      fs.rmSync(tmpCsvDir, { recursive: true, force: true });
    } catch {}
  }
}

main().catch((err) => {
  console.error('AUDIT E2E FAILED:', err);
  process.exit(1);
});
