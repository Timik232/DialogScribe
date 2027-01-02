export interface EditorSegment {
	text: string;
	start: number;
	end: number;
	speaker?: string;
}

/** Server detail shape: recent records carry start/end, old Live records carry `timestamp` only. */
export interface LegacySegment {
	text: string;
	start?: number;
	end?: number;
	timestamp?: number;
	speaker?: string;
}

export interface Highlight {
	start: number;
	end: number | null;
	label: string;
}

export interface Draft {
	readonly title: string;
	readonly segments: EditorSegment[];
	readonly speaker_names: Record<string, string>;
	readonly highlights: Highlight[];
	readonly replaceTranscript?: true;
}

type TranscriptPatch = Partial<Omit<Draft, 'replaceTranscript'>>;

export function transcriptPatch(draft: Draft, saved: Draft): TranscriptPatch {
	return {
		...(draft.title !== saved.title ? { title: draft.title } : {}),
		...(draft.replaceTranscript || JSON.stringify(draft.segments) !== JSON.stringify(saved.segments) ? { segments: draft.segments } : {}),
		...(JSON.stringify(draft.speaker_names) !== JSON.stringify(saved.speaker_names) ? { speaker_names: draft.speaker_names } : {}),
		...(JSON.stringify(draft.highlights) !== JSON.stringify(saved.highlights) ? { highlights: draft.highlights } : {})
	};
}

export function transcriptSaveMode(
	patch: TranscriptPatch,
	state: { readonly busy: boolean; readonly pendingRestore: boolean; readonly mismatch: boolean; readonly conflict: boolean }
): 'save' | 'overwrite' | null {
	if (state.busy || state.pendingRestore || (state.mismatch && patch.segments) || !Object.keys(patch).length) return null;
	return state.conflict ? 'overwrite' : 'save';
}

export interface VersionContent {
	readonly title?: string | null;
	readonly full_text: string;
	readonly segments_json?: LegacySegment[] | null;
	readonly speaker_names?: Record<string, string> | null;
	readonly highlights?: Highlight[] | null;
}

export function turnAtMark(segments: readonly EditorSegment[], start: number): number {
	const index = segments.findIndex((segment) => segment.start >= start || segment.end > start);
	return index === -1 ? segments.length - 1 : index;
}

/** The server rejects end > duration + 0.05; the client mirrors that so a save never leaves the page. */
export const END_TOLERANCE_SECONDS = 0.05;

export function normalizeSegments(segments: LegacySegment[] | null | undefined, text: string, duration: number): EditorSegment[] {
	if (!segments?.length) return text ? [{ text, start: 0, end: duration || 0 }] : [];
	const firstTimestamp = segments.find((segment) => typeof segment.timestamp === 'number')?.timestamp ?? 0;
	const startAt = (segment: LegacySegment) => segment.start ?? Math.max(0, (segment.timestamp ?? firstTimestamp) - firstTimestamp);
	return segments.map((segment, index) => {
		const start = startAt(segment);
		const end = Math.max(start, segment.end ?? (segments[index + 1] ? startAt(segments[index + 1]) : duration || start));
		return { text: segment.text, start, end, ...(segment.speaker ? { speaker: segment.speaker } : {}) };
	});
}

export function splitSegment(segment: EditorSegment, cursor: number): [EditorSegment, EditorSegment] {
	const at = Math.max(0, Math.min(cursor, segment.text.length));
	const time = segment.start + (segment.end - segment.start) * (segment.text.length ? at / segment.text.length : 0);
	return [{ ...segment, text: segment.text.slice(0, at), end: time }, { ...segment, text: segment.text.slice(at), start: time }];
}

function needsSpace(left: string, right: string): boolean {
	return left.length > 0 && right.length > 0 && !/\s$/.test(left) && !/^\s/.test(right);
}

export function mergeSegments(first: EditorSegment, second: EditorSegment): EditorSegment {
	return {
		...first,
		text: first.text + (needsSpace(first.text, second.text) ? ' ' : '') + second.text,
		start: Math.min(first.start, second.start),
		end: Math.max(first.end, second.end)
	};
}

export function replaceText(text: string, search: string, replacement: string): string {
	return search ? text.split(search).join(replacement) : text;
}

export function countMatches(segments: readonly EditorSegment[], search: string): number {
	if (!search) return 0;
	return segments.reduce((total, segment) => total + segment.text.split(search).length - 1, 0);
}

/** Russian messages for everything the server would reject, in turn order. */
export function validateDraft(segments: readonly EditorSegment[], duration: number): string[] {
	if (!segments.length) return ['Добавьте хотя бы одну реплику'];
	const errors: string[] = [];
	segments.forEach((segment, index) => {
		const n = index + 1;
		if (!segment.text.trim()) errors.push(`Реплика ${n} пуста`);
		if (!Number.isFinite(segment.start) || !Number.isFinite(segment.end)) errors.push(`Реплика ${n}: укажите время начала и конца`);
		else {
			if (segment.start < 0) errors.push(`Начало реплики ${n} раньше нуля`);
			if (segment.end < segment.start) errors.push(`Конец реплики ${n} раньше начала`);
			if (index > 0 && segment.start < segments[index - 1].start) errors.push(`Начала реплик должны идти по возрастанию (реплика ${n})`);
			if (segment.end > duration + END_TOLERANCE_SECONDS) errors.push(`Конец реплики ${n} позже конца записи`);
		}
	});
	return errors;
}

function collapse(text: string): string {
	return text.replace(/\s+/g, ' ').trim();
}

/** True when the saved full_text disagrees with the saved turns (the old editor saved full_text only). */
export function fullTextDiffers(fullText: string, segments: readonly EditorSegment[]): boolean {
	return collapse(fullText) !== collapse(segments.map((segment) => segment.text).join(' '));
}

export function prepareVersionRestore(
	version: VersionContent,
	current: { readonly title: string; readonly duration: number }
): { turns: Draft; fullText: Draft | null } {
	const turns: Draft = {
		title: version.title ?? current.title,
		segments: normalizeSegments(version.segments_json, version.full_text, current.duration),
		speaker_names: { ...version.speaker_names },
		highlights: (version.highlights ?? []).map((highlight) => ({ ...highlight })),
		replaceTranscript: true
	};
	const fullText = fullTextDiffers(version.full_text, turns.segments)
		? { ...turns, segments: [{ text: version.full_text, start: 0, end: current.duration }] }
		: null;
	return { turns, fullText };
}
