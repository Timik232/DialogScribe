/**
 * Dates that come from the API.
 *
 * The server and the database run in UTC; datetimes are stored without an offset and
 * serialized as "2026-11-29T09:29:51.046818". Two traps in the browser:
 *  - `new Date()` reads a date-time WITHOUT an offset as LOCAL time, so a transcript saved at
 *    12:29 MSK was displayed as 09:29 (and after 00:00 MSK even with the previous day's date);
 *  - some engines reject more than three fractional digits and return Invalid Date.
 * Always go through `parseServerDate` / `formatDateTime` instead of `new Date(raw)`.
 */
const SERVER_DATETIME =
	/^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$/i;

/** Parse an API datetime as the UTC instant it denotes; null when absent or unparsable. */
export function parseServerDate(value: string | null | undefined): Date | null {
	if (!value) return null;
	const trimmed = value.trim();
	const m = SERVER_DATETIME.exec(trimmed);
	// Anything the API does not produce is read by the engine's own rules (date-only → UTC
	// midnight); offsets are kept as written, so the instant is never shifted twice.
	const d = new Date(m ? `${m[1]}.${(m[2] ?? '').slice(0, 3).padEnd(3, '0')}${m[3] ?? 'Z'}` : trimmed);
	return Number.isNaN(d.getTime()) ? null : d;
}

const pad = (n: number) => String(n).padStart(2, '0');

/** "29.11.2026 12:29" in the browser's local time zone. */
export function formatDateTime(value: string | null | undefined, fallback = '—'): string {
	const d = parseServerDate(value);
	if (!d) return fallback;
	return `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()} ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

/** "29.11.2026" in the browser's local time zone. */
export function formatDateOnly(value: string | null | undefined, fallback = '—'): string {
	const d = parseServerDate(value);
	if (!d) return fallback;
	return `${pad(d.getDate())}.${pad(d.getMonth() + 1)}.${d.getFullYear()}`;
}
