// Drives the real Electron app against a running demo-mode API:
//   docker compose -f compose.yaml -f compose.dev.yaml up --build -d redis api worker
//   SHORTLIST_TEST_API_SECRET=<API_SECRET from .env> npm run test:e2e
const { test, expect, _electron: electron } = require('@playwright/test');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const secret = process.env.SHORTLIST_TEST_API_SECRET;
const apiUrl = process.env.SHORTLIST_TEST_API_URL || 'http://127.0.0.1:8000';
const shots = process.env.SHORTLIST_SCREENSHOTS;

test.skip(!secret, 'Set SHORTLIST_TEST_API_SECRET to the API_SECRET of a running demo API.');

async function shot(page, name) {
  if (shots) await page.screenshot({ path: path.join(shots, name) });
}

test('first run settings, full demo match, isolation and external links', async () => {
  const userData = fs.mkdtempSync(path.join(os.tmpdir(), 'shortlist-e2e-'));
  const app = await electron.launch({
    args: [...(process.platform === 'linux' ? ['--no-sandbox'] : []), path.resolve(__dirname, '../..')],
    env: {
      ...process.env,
      SHORTLIST_USER_DATA: userData,
      // Headless Linux has no keyring; Windows and macOS always use real storage.
      SHORTLIST_ALLOW_PLAINTEXT_STORAGE: process.platform === 'linux' ? '1' : '',
    },
  });
  try {
    // External links are captured instead of launching a browser.
    await app.evaluate(({ shell }) => {
      globalThis.__opened = [];
      shell.openExternal = async (url) => {
        globalThis.__opened.push(url);
      };
    });
    const pages = () => app.windows();
    await expect.poll(() => pages().length, { timeout: 30_000 }).toBe(2);
    const settings = pages().find((p) => p.url().startsWith('shortlist://settings/'));
    const main = pages().find((p) => p.url().startsWith('http://127.0.0.1:'));
    expect(settings && main).toBeTruthy();

    await expect(settings.locator('#apiUrl')).toHaveValue('http://127.0.0.1:8000');
    await settings.locator('#apiUrl').fill(apiUrl);
    await settings.locator('#test').click();
    await expect(settings.locator('#status')).toContainText('reachable. Enter the API secret');
    await settings.locator('#secret').fill('x'.repeat(40));
    await settings.locator('#test').click();
    await expect(settings.locator('#status')).toContainText('rejected this secret');
    await settings.locator('#secret').fill(secret);
    await settings.locator('#test').click();
    await expect(settings.locator('#status')).toHaveText('Connected (demo mode).');
    await shot(settings, 'settings.png');
    await settings.locator('#save').click();
    await expect.poll(() => pages().length).toBe(1);

    // The secret is encrypted at rest and absent from the renderer.
    const stored = fs.readFileSync(path.join(userData, 'settings.json'), 'utf8');
    expect(stored).not.toContain(secret);
    expect(JSON.parse(stored).encryptedSecret).toBeTruthy();
    const isolation = await main.evaluate(() => ({
      require: typeof window.require,
      process: typeof window.process,
      bridge: typeof window.shortlistSettings,
      html: document.documentElement.outerHTML,
    }));
    expect(isolation.require).toBe('undefined');
    expect(isolation.process).toBe('undefined');
    expect(isolation.bridge).toBe('undefined');
    expect(isolation.html).not.toContain(secret);

    await expect(main.getByText('You’re in demo mode.')).toBeVisible();
    await shot(main, 'app-empty.png');
    await main.locator('#resume').setInputFiles(path.resolve(__dirname, '../../../web/public/sample-resume.txt'));
    await main.getByRole('button', { name: 'Find my matches' }).click();
    await expect(main.getByRole('heading', { name: 'Full Stack Engineer', exact: true })).toBeVisible({
      timeout: 60_000,
    });
    await expect(main.getByRole('button', { name: 'View role', exact: true })).toHaveCount(5);
    // Let the result cards finish animating in before capturing them.
    await main.waitForTimeout(1500);
    await main.evaluate(() => window.scrollTo(0, 0));
    await shot(main, 'app-results.png');
    await main.getByRole('button', { name: 'Review the reasoning' }).first().click();
    await shot(main, 'app-reasoning.png');
    await main.getByRole('checkbox', { name: 'Compare Full Stack Engineer' }).check();
    await main.getByRole('checkbox', { name: 'Compare Backend Engineer' }).check();
    await main.getByRole('button', { name: 'Compare (2)', exact: true }).click();
    await expect(main.getByRole('heading', { name: 'Compare your options' })).toBeVisible();
    await shot(main, 'app-compare.png');
    await main.getByRole('button', { name: 'Close', exact: true }).click();
    await main.getByRole('button', { name: 'Delete this comparison' }).click();
    await expect(main.getByRole('heading', { name: 'A role that fits your story.' })).toBeVisible();

    // New windows and off-site navigation go to the system browser.
    const appUrl = main.url();
    await main.evaluate(() => window.open('https://example.com/job/1', '_blank'));
    await main.evaluate(() => {
      location.href = 'https://example.org/apply';
    });
    await expect
      .poll(() => app.evaluate(() => globalThis.__opened))
      .toEqual(['https://example.com/job/1', 'https://example.org/apply']);
    expect(main.url()).toBe(appUrl);
    expect(pages()).toHaveLength(1);

  } finally {
    await app.close();
    fs.rmSync(userData, { recursive: true, force: true });
  }
});
