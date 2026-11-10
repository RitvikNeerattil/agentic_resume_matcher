/** Short jobs update promptly; long reviews and transient outages make fewer requests. */
export function pollDelay(elapsedMs: number, consecutiveErrors = 0) {
  const normal =
    elapsedMs < 30_000 ? 3_000 : elapsedMs < 120_000 ? 8_000 : 15_000;
  return Math.min(
    30_000,
    Math.max(normal, 3_000 * 2 ** Math.min(consecutiveErrors, 4)),
  );
}
