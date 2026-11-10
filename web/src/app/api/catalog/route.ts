import { NextRequest } from "next/server";
import { proxy } from "@/lib/backend";
export const runtime = "nodejs";
export const maxDuration = 30;
export function GET(request: NextRequest) {
  return proxy(request, "/catalog");
}
