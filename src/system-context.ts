/** True when the running Pi host supports CacheWarmer / `cache_warming_decision` (Pi >= 0.86.0). */
export function supportsCacheWarming(version: unknown): boolean {
	if (typeof version !== "string") return false;
	const match = /^v?(\d+)\.(\d+)\.(\d+)/.exec(version.trim());
	if (!match) return false;
	const major = Number(match[1]);
	const minor = Number(match[2]);
	return major > 0 || minor >= 86;
}
