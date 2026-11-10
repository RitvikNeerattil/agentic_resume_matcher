import type { NextConfig } from "next";
import { backendEnvironment } from "./config/environment.mjs";

// Catch missing production/preview settings before a broken site is deployed.
if (process.env.VERCEL === "1") backendEnvironment(process.env);

const config: NextConfig = {
  // Vercel uses its native Next.js adapter; only Docker needs the extra server copy.
  ...(process.env.BUILD_STANDALONE === "1"
    ? { output: "standalone" as const }
    : {}),
  poweredByHeader: false,
  async headers() {
    return [
      {
        source: "/:path*",
        headers: [
          { key: "X-Content-Type-Options", value: "nosniff" },
          { key: "Referrer-Policy", value: "same-origin" },
          { key: "X-Frame-Options", value: "DENY" },
        ],
      },
    ];
  },
};
export default config;
