// @ts-check
const { defineConfig } = require('@playwright/test');
module.exports = defineConfig({
  testDir: './tests/e2e',
  timeout: 120_000,
  workers: 1,
  use: { trace: 'retain-on-failure' },
});
