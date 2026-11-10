import { NextRequest, NextResponse } from "next/server";
import { proxy } from "@/lib/backend";
type Context = { params: Promise<{ id: string }> };
export const runtime = "nodejs";
export const maxDuration = 30;
async function handle(request: NextRequest, context: Context) {
  const { id } = await context.params;
  if (!/^[a-f0-9]{48}$/.test(id))
    return NextResponse.json(
      { detail: "Comparison not found." },
      { status: 404 },
    );
  return proxy(request, `/matches/${id}`);
}
export const GET = handle;
export const DELETE = handle;
