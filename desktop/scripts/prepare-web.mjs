// Builds ../web as a Next.js standalone server and copies it to ./web-server,
// the folder the Electron main process runs (and electron-builder packages).
import { spawnSync } from "node:child_process";
import { cpSync, existsSync, readdirSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const desktop = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const web = path.resolve(desktop, "..", "web");
const output = path.join(desktop, "web-server");
const npm = process.platform === "win32" ? "npm.cmd" : "npm";

function run(args) {
  const env = { ...process.env, BUILD_STANDALONE: "1", NEXT_TELEMETRY_DISABLED: "1" };
  // A Vercel flag would make next.config validate deployment settings.
  delete env.VERCEL;
  const result = spawnSync(npm, args, {
    cwd: web,
    env,
    stdio: "inherit",
    shell: process.platform === "win32",
  });
  if (result.status !== 0) process.exit(result.status ?? 1);
}

if (!existsSync(path.join(web, "node_modules"))) run(["ci"]);
run(["run", "build"]);

const standalone = path.join(web, ".next", "standalone");
if (!existsSync(path.join(standalone, "server.js"))) {
  console.error("web/.next/standalone/server.js is missing; the standalone build failed.");
  process.exit(1);
}
rmSync(output, { recursive: true, force: true });
cpSync(standalone, output, { recursive: true });
cpSync(path.join(web, ".next", "static"), path.join(output, ".next", "static"), { recursive: true });
if (existsSync(path.join(web, "public"))) {
  cpSync(path.join(web, "public"), path.join(output, "public"), { recursive: true });
}
// Next copies .env files into standalone output. Settings come from the desktop
// app at runtime, so never ship local credentials inside the installer.
for (const name of readdirSync(output)) {
  if (name.startsWith(".env")) rmSync(path.join(output, name), { force: true });
}
console.log(`Standalone web server ready in ${path.relative(process.cwd(), output) || "."}`);
