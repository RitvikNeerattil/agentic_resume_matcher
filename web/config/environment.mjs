/** Validate server configuration without including supplied values in errors.
 * @param {Record<string, string | undefined>} environment
 */
export function backendEnvironment(environment) {
  const value = environment.MATCH_API_URL;
  if (!value) throw new Error("Set MATCH_API_URL to the matching API origin.");
  let url;
  try {
    url = new URL(value);
  } catch {
    throw new Error("MATCH_API_URL must be an absolute HTTP(S) origin.");
  }
  if (
    !["http:", "https:"].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    url.pathname !== "/"
  ) {
    throw new Error(
      "MATCH_API_URL must be an HTTP(S) origin without credentials, path, query or fragment.",
    );
  }
  if (
    environment.VERCEL === "1" &&
    (url.protocol !== "https:" ||
      /^(localhost|127\..*|\[::1\]|.*\.localhost|.*\.local)$/i.test(
        url.hostname,
      ))
  ) {
    throw new Error(
      "Vercel requires a reachable HTTPS MATCH_API_URL; a local Docker URL cannot be used.",
    );
  }
  const secret = environment.API_SECRET;
  if (
    !secret ||
    secret.length < 32 ||
    /replace|random-secret|same-random-secret/i.test(secret) ||
    /[\r\n]/.test(secret)
  ) {
    throw new Error(
      "Set API_SECRET to a random secret of at least 32 characters, shared with the matching API.",
    );
  }
  const bypass = environment.MATCH_API_BYPASS_SECRET;
  if (bypass && /[\r\n]/.test(bypass))
    throw new Error("MATCH_API_BYPASS_SECRET must be a single-line value.");
  return { origin: url.origin, secret, bypass };
}
