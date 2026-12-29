const STORAGE_KEY = 'dialogscribe_transcription';

export function markReplaceable(token: string, expected: string | null): boolean {
	const raw = localStorage.getItem(STORAGE_KEY);
	if (!raw || raw !== expected) return false;
	const payload = JSON.parse(raw);
	if (payload.version !== 2 || !payload.data) return false;
	localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...payload, replacementToken: token }));
	return true;
}

export function ownsReplacement(token: string | null): boolean {
	if (!token) return false;
	const raw = localStorage.getItem(STORAGE_KEY);
	if (!raw) return false;
	try {
		return JSON.parse(raw).replacementToken === token;
	} catch {
		return false;
	}
}
