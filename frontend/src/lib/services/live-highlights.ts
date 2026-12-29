import type { LiveTranscriptSegment } from './live-stream-protocol';

export interface LiveHighlight {
	start: number;
	end: number | null;
	label: string;
}

export type TimedSegment = LiveTranscriptSegment & { start: number; end: number };

export interface LiveSavePayload {
	full_text: string;
	segments: LiveTranscriptSegment[];
	highlights: LiveHighlight[];
	duration: number;
}

/** Monotonic capture time, excluding pauses. */
export class RecordingClock {
	private elapsed = 0;
	private startedAt: number | null = null;

	start(now: number): void {
		if (this.startedAt !== null) return;
		this.startedAt = now;
	}

	pause(now: number): void {
		if (this.startedAt === null) return;
		const duration = Math.max(0, now - this.startedAt);
		this.elapsed += duration / 1000;
		this.startedAt = null;
	}

	seconds(now: number): number {
		return this.elapsed + (this.startedAt === null ? 0 : Math.max(0, now - this.startedAt) / 1000);
	}
}

/** Close an interval: `end` must exceed `start`, otherwise the mark stays a point. */
export function closeInterval(highlights: readonly LiveHighlight[], index: number, end: number): LiveHighlight[] {
	return highlights.map((item, i) =>
		i === index ? { ...item, end: end > item.start ? end : null } : item
	);
}

function hasRange(segment: LiveTranscriptSegment): segment is TimedSegment {
	const { start, end } = segment;
	return typeof start === 'number' && Number.isFinite(start) && start >= 0
		&& typeof end === 'number' && Number.isFinite(end) && end >= start;
}

export function normalizeSegment(segment: LiveTranscriptSegment, sessionOffset: number): LiveTranscriptSegment {
	if (hasRange(segment) && (segment.end > segment.start || segment.covered_word_n !== undefined)) {
		return { ...segment, start: sessionOffset + segment.start, end: sessionOffset + segment.end };
	}
	// Legacy timestamps are ASR receipt times, not evidence of captured speech.
	const { start, end, ...untimed } = segment;
	return untimed;
}

export function highlightText(segments: readonly LiveTranscriptSegment[], mark: LiveHighlight): string {
	return segments.filter((segment) => hasRange(segment)
		&& segment.start <= (mark.end ?? mark.start) && segment.end >= mark.start
	).map((segment) => segment.text).join(' ');
}

/**
 * The exact POST body the server needs: segments ordered by `start` across
 * audio sources, `full_text` as the space-joined turn texts (the server
 * regenerates it from the cleaned turns only in that form) and a duration
 * that covers every segment and mark.
 */
export function prepareSave(
	segments: readonly LiveTranscriptSegment[],
	highlights: readonly LiveHighlight[],
	activeInterval: number | null,
	elapsed: number
): LiveSavePayload {
	const closed = activeInterval === null ? [...highlights] : closeInterval(highlights, activeInterval, elapsed);
	const ordered = [...segments];
	// Untimed text has no chronological sort key; preserve arrival order in a mixed save.
	if (ordered.every(hasRange)) ordered.sort((a, b) => a.start - b.start);
	const duration = Math.max(elapsed, ...closed.map((item) => item.end ?? item.start), ...ordered.map((item) => item.end ?? 0));
	return { full_text: ordered.map((item) => item.text).join(' '), segments: ordered, highlights: closed, duration };
}
