import "server-only";
import { randomBytes } from "node:crypto";
import { NextRequest, NextResponse } from "next/server.js";
import { backendEnvironment } from "../../config/environment.mjs";

const COOKIE = "shortlist_session";
const LIMIT = 4 * 1024 * 1024;

function errorResponse(detail: string, status: number) {
  return NextResponse.json(
    { detail },
    { status, headers: { "Cache-Control": "private, no-store" } },
  );
}

export async function proxy(request: NextRequest, path: string) {
  const mutating = request.method !== "GET";
  // Next's internal URL may use the container port; browsers send the public Host.
  const origin = request.headers.get("origin");
  let sameOrigin = false;
  try {
    const parsed = origin ? new URL(origin) : null;
    const protocol =
      request.headers.get("x-forwarded-proto")?.split(",")[0].trim() ||
      request.nextUrl.protocol.replace(":", "");
    sameOrigin =
      !!parsed &&
      parsed.host === request.headers.get("host") &&
      parsed.protocol === `${protocol}:`;
  } catch {
    /* invalid origin */
  }
  if (mutating && !sameOrigin) {
    return errorResponse("This request must come from this site.", 403);
  }
  const existing = request.cookies.get(COOKIE)?.value;
  const session =
    existing && /^[a-f0-9]{64}$/.test(existing)
      ? existing
      : randomBytes(32).toString("hex");
  let config;
  try {
    config = backendEnvironment(process.env);
  } catch {
    return errorResponse(
      "Connect the matching API to get started. See the deployment README.",
      503,
    );
  }
  const declaredSize = Number(request.headers.get("content-length") || 0);
  if (declaredSize > LIMIT)
    return errorResponse("The total upload must be smaller than 4 MB.", 413);
  let body: Buffer | undefined;
  if (request.body) {
    const chunks: Uint8Array[] = [];
    let bytes = 0;
    const reader = request.body.getReader();
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      bytes += value.length;
      if (bytes > LIMIT) {
        await reader.cancel();
        return errorResponse(
          "The total upload must be smaller than 4 MB.",
          413,
        );
      }
      chunks.push(value);
    }
    body = Buffer.concat(chunks);
  }
  try {
    const upstream = await fetch(`${config.origin}${path}`, {
      method: request.method,
      body: body ? new Uint8Array(body).buffer : undefined,
      headers: {
        Authorization: `Bearer ${config.secret}`,
        "X-Session-Token": session,
        ...(config.bypass
          ? { "x-vercel-protection-bypass": config.bypass }
          : {}),
        ...(body
          ? {
              "Content-Type":
                request.headers.get("content-type") ||
                "application/octet-stream",
            }
          : {}),
      },
      cache: "no-store",
      redirect: "error",
      signal: AbortSignal.timeout(25_000),
    });
    // A protected Vercel backend can return an HTML gate; never forward it as JSON.
    if (
      upstream.status !== 204 &&
      !upstream.headers.get("content-type")?.includes("application/json")
    ) {
      await upstream.body?.cancel();
      return errorResponse(
        "The matching API did not return JSON. Check its URL and deployment protection settings.",
        502,
      );
    }
    const response = new NextResponse(
      upstream.status === 204
        ? null
        : upstream.status >= 500
          ? JSON.stringify({
              detail:
                "The matching service is unavailable. Please try again shortly.",
            })
          : await upstream.text(),
      {
        status: upstream.status,
        headers: {
          "Content-Type": "application/json",
          "Cache-Control": "private, no-store",
        },
      },
    );
    if (existing !== session)
      response.cookies.set(COOKIE, session, {
        httpOnly: true,
        secure:
          request.nextUrl.protocol === "https:" ||
          request.headers.get("x-forwarded-proto") === "https",
        sameSite: "strict",
        path: "/",
        maxAge: 7200,
      });
    return response;
  } catch {
    return errorResponse(
      "The matching service is unavailable. Please try again shortly.",
      503,
    );
  }
}
