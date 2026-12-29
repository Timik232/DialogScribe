export interface LibraryFilters {
	q: string;
	tags: string[];
	from: string;
	to: string;
}

export function localDayInstant(day: string, nextDay = false): string {
	const [year, month, date] = day.split('-').map(Number);
	const instant = new Date(0);
	instant.setFullYear(year, month - 1, date + (nextDay ? 1 : 0));
	instant.setHours(0, 0, 0, 0);
	return instant.toISOString();
}

export const MAX_LIBRARY_TAGS = 20;

export function filterPayload(filters: LibraryFilters) {
	if (filters.tags.length > MAX_LIBRARY_TAGS) throw new RangeError('Можно выбрать не более 20 тегов');
	return {
		...(filters.q.trim() ? { q: filters.q.trim() } : {}),
		...(filters.tags.length ? { tags: filters.tags } : {}),
		...(filters.from ? { date_from: localDayInstant(filters.from) } : {}),
		...(filters.to ? { date_to: localDayInstant(filters.to, true) } : {})
	};
}

export function listParams(filters: LibraryFilters, limit: number, offset: number): URLSearchParams {
	const payload = filterPayload(filters);
	const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
	if (payload.q) params.set('q', payload.q);
	for (const tag of payload.tags ?? []) params.append('tag', tag);
	if (payload.date_from) params.set('date_from', payload.date_from);
	if (payload.date_to) params.set('date_to', payload.date_to);
	return params;
}

export function addTag(tags: string[], input: string): { tags: string[]; error: string } {
	const tag = input.trim();
	if (!tag) return { tags, error: 'Введите название тега' };
	if (tag.length > 40) return { tags, error: 'Тег не должен превышать 40 символов' };
	if (tags.some((current) => current.toLowerCase() === tag.toLowerCase())) return { tags, error: 'Тег уже добавлен' };
	if (tags.length >= MAX_LIBRARY_TAGS) return { tags, error: 'Можно добавить не более 20 тегов' };
	return { tags: [...tags, tag], error: '' };
}

export interface ChatSource {
	number: number;
	transcription_id: string;
	title: string;
	created_at: string;
	excerpt: string;
	segment_index: number | null;
	start: number | null;
	revision: number;
}

export interface ChatMessage {
	role: 'user' | 'assistant';
	content: string;
	sources?: ChatSource[];
	meetingCount?: number;
}

export function chatHistory(messages: ChatMessage[]) {
	return messages.filter(({ role }) => role === 'user').slice(-8)
		.map(({ role, content }) => ({ role, content: content.slice(0, 4000) }));
}
