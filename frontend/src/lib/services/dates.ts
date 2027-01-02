/** API dates without an offset are UTC, not browser-local. Trim fractions to milliseconds for older engines. */
const SERVER_DATETIME =
	/^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$/i;

/** Parse an API datetime as the UTC instant it denotes; null when absent or unparsable. */
export function parseServerDate(value: string | null | undefined): Date | null {
	if (!value) return null;
	const trimmed = value.trim();
	const m = SERVER_DATETIME.exec(trimmed);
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
