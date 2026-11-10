import assert from "node:assert/strict";
import { test } from "node:test";
import { NextRequest } from "next/server.js";
import { proxy } from "../../src/lib/backend.ts";

const secret = "a".repeat(64);
function setup(t, fetch) {
  const before = { ...process.env };
  process.env.VERCEL = "1";
  process.env.MATCH_API_URL = "https://matcher.example.com";
  process.env.API_SECRET = secret;
  process.env.MATCH_API_BYPASS_SECRET = "backend-private-bypass";
  t.mock.method(globalThis, "fetch", fetch);
  t.after(() => {
    process.env = before;
  });
}

function request(method = "GET", headers = {}) {
  return new NextRequest("https://shortlist.example.com/api/matches", {
    method,
    headers: {
      host: "shortlist.example.com",
      origin: "https://shortlist.example.com",
      ...headers,
    },
  });
}

test("proxy sends service and protection credentials only upstream and returns a secure private session", async (t) => {
  setup(t, async (url, options) => {
    assert.equal(url, "https://matcher.example.com/catalog");
    assert.equal(options.headers.Authorization, `Bearer ${secret}`);
    assert.equal(
      options.headers["x-vercel-protection-bypass"],
      "backend-private-bypass",
    );
    assert.match(options.headers["X-Session-Token"], /^[a-f0-9]{64}$/);
    assert.equal(options.redirect, "error");
    return Response.json({ count: 12 });
  });
  const response = await proxy(request(), "/catalog");
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("Cache-Control"), "private, no-store");
  assert.match(response.headers.get("set-cookie"), /HttpOnly/i);
  assert.match(response.headers.get("set-cookie"), /Secure/i);
  assert.match(response.headers.get("set-cookie"), /SameSite=strict/i);
  assert.equal(response.headers.get("x-vercel-protection-bypass"), null);
  assert.equal(response.headers.get("Authorization"), null);
  assert.deepEqual(await response.json(), { count: 12 });
});

test("same-origin mutations work behind a proxy and cross-origin or cross-scheme ones never reach the API", async (t) => {
  let calls = 0;
  setup(t, async () => {
    calls++;
    return new Response(null, { status: 204 });
  });
  assert.equal((await proxy(request("DELETE"), "/matches/id")).status, 204);
  for (const origin of [
    "https://untrusted.example.com",
    "http://shortlist.example.com",
    "null",
  ]) {
    const response = await proxy(request("POST", { origin }), "/matches");
    assert.equal(response.status, 403);
    assert.equal(response.headers.get("Cache-Control"), "private, no-store");
  }
  const containerRequest = new NextRequest(
    "http://localhost:3000/api/matches",
    {
      method: "POST",
      headers: {
        host: "shortlist.example.com",
        origin: "https://shortlist.example.com",
        "x-forwarded-proto": "https",
      },
    },
  );
  assert.equal((await proxy(containerRequest, "/matches")).status, 204);
  assert.equal(calls, 2);
});

test("HTML deployment gates and oversized requests produce actionable uncached JSON", async (t) => {
  let calls = 0;
  setup(t, async () => {
    calls++;
    return new Response("<html>private gate</html>", {
      status: 401,
      headers: { "Content-Type": "text/html" },
    });
  });
  const gated = await proxy(request(), "/catalog");
  assert.equal(gated.status, 502);
  assert.match((await gated.json()).detail, /deployment protection/);
  const oversized = await proxy(
    request("POST", { "Content-Length": String(5 * 1024 * 1024) }),
    "/matches",
  );
  assert.equal(oversized.status, 413);
  assert.equal(calls, 1);
  assert.equal(oversized.headers.get("Cache-Control"), "private, no-store");
});
