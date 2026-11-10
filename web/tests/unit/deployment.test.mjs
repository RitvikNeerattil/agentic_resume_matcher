import assert from "node:assert/strict";
import { test } from "node:test";
import { backendEnvironment } from "../../config/environment.mjs";
import { pollDelay } from "../../src/lib/polling.ts";

const secret = "a".repeat(64);
const production = {
  VERCEL: "1",
  API_SECRET: secret,
  MATCH_API_URL: "https://matcher.example.com",
};

test("Vercel accepts a protected HTTPS API and local development accepts Docker HTTP", () => {
  assert.deepEqual(
    backendEnvironment({
      ...production,
      MATCH_API_BYPASS_SECRET: "private-bypass",
    }),
    {
      origin: "https://matcher.example.com",
      secret,
      bypass: "private-bypass",
    },
  );
  assert.equal(
    backendEnvironment({
      API_SECRET: secret,
      MATCH_API_URL: "http://api:8000/",
    }).origin,
    "http://api:8000",
  );
});

test("Vercel rejects missing/placeholder settings, local origins and embedded credentials", () => {
  for (const override of [
    { MATCH_API_URL: undefined },
    { API_SECRET: undefined },
    { API_SECRET: "short" },
    { API_SECRET: "replace-with-a-random-secret-of-at-least-32-characters" },
    { MATCH_API_URL: "http://api:8000" },
    { MATCH_API_URL: "https://localhost" },
    { MATCH_API_URL: "https://127.0.0.1" },
    { MATCH_API_URL: "https://[::1]" },
    { MATCH_API_URL: "https://name:password@example.com" },
    { MATCH_API_URL: "https://example.com/api" },
    { MATCH_API_URL: "https://example.com?token=private" },
    { MATCH_API_URL: "file:///tmp/api" },
  ])
    assert.throws(() => backendEnvironment({ ...production, ...override }));
});

test("validation errors do not echo private settings", () => {
  const privateValue = "highly-private-value";
  assert.throws(
    () =>
      backendEnvironment({
        ...production,
        MATCH_API_URL: `https://u:${privateValue}@example.com`,
      }),
    (error) => !error.message.includes(privateValue),
  );
});

test("polling backs off for long reviews and outages, then recovers", () => {
  assert.equal(pollDelay(0), 3000);
  assert.equal(pollDelay(60_000), 8000);
  assert.equal(pollDelay(180_000), 15_000);
  assert.equal(pollDelay(0, 3), 24_000);
  assert.equal(pollDelay(0, 20), 30_000);
  assert.equal(pollDelay(0, 0), 3000);
});
