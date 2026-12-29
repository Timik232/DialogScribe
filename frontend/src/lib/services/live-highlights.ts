import type { LiveTranscriptSegment } from './live-stream-protocol';

export interface LiveHighlight {
	start: number;
	end: number | null;
	label: string;
}

export type TimedSegment = LiveTranscriptSegment & { start: number; end: number };

export interface LiveSavePayload {
	full_text: string;
	segments: TimedSegment[];
	highlights: LiveHighlight[];
	duration: number;
}

interface RecordingSpan {
	wallStart: number;
	wallEnd: number;
	offset: number;
}

/** Monotonic capture time, with wall-clock spans for server timestamps. */
export class RecordingClock {
	private elapsed = 0;
	private startedAt: number | null = null;
	private spans: RecordingSpan[] = [];

	start(now: number, wallNow: number): void {
		if (this.startedAt !== null) return;
		this.startedAt = now;
		this.spans.push({ wallStart: wallNow, wallEnd: Infinity, offset: this.elapsed });
	}

	pause(now: number): void {
		if (this.startedAt === null) return;
		const duration = Math.max(0, now - this.startedAt);
		this.elapsed += duration / 1000;
		const span = this.spans[this.spans.length - 1];
		span.wallEnd = span.wallStart + duration;
		this.startedAt = null;
	}

	seconds(now: number): number {
		return this.elapsed + (this.startedAt === null ? 0 : Math.max(0, now - this.startedAt) / 1000);
	}

	atWallTime(wallTime: number): number | null {
		const span = this.spans.findLast((item) => wallTime >= item.wallStart);
		if (!span) return null;
		return span.offset + (Math.min(wallTime, span.wallEnd) - span.wallStart) / 1000;
	}
}

/** Close an interval: `end` must exceed `start`, otherwise the mark stays a point. */
export function closeInterval(highlights: readonly LiveHighlight[], index: number, end: number): LiveHighlight[] {
	return highlights.map((item, i) =>
		i === index ? { ...item, end: end > item.start ? end : null } : item
	);
}

export function normalizeSegment(
	segment: LiveTranscriptSegment,
	clock: RecordingClock,
	now: number,
	sessionOffset: number
): TimedSegment {
	const timestamp = segment.timestamp;
	const wallTime = timestamp > 100_000_000_000 ? timestamp : timestamp * 1000;
	const relative = timestamp > 1_000_000_000 ? clock.atWallTime(wallTime) : sessionOffset + timestamp;
	const fallback = Math.max(0, Math.min(clock.seconds(now), relative ?? clock.seconds(now)));
	const start = typeof segment.start === 'number' && Number.isFinite(segment.start)
		? Math.max(0, sessionOffset + segment.start) : fallback;
	const end = typeof segment.end === 'number' && Number.isFinite(segment.end)
		? Math.max(start, sessionOffset + segment.end) : start;
	return { ...segment, start, end };
}

/**
 * The exact POST body the server needs: segments ordered by `start` across
 * audio sources, `full_text` as the space-joined turn texts (the server
 * regenerates it from the cleaned turns only in that form) and a duration
 * that covers every segment and mark.
 */
export function prepareSave(
	segments: readonly TimedSegment[],
	highlights: readonly LiveHighlight[],
	activeInterval: number | null,
	elapsed: number
): LiveSavePayload {
	const closed = activeInterval === null ? [...highlights] : closeInterval(highlights, activeInterval, elapsed);
	const ordered = [...segments].sort((a, b) => a.start - b.start);
	const duration = Math.max(elapsed, ...closed.map((item) => item.end ?? item.start), ...ordered.map((item) => item.end));
	return { full_text: ordered.map((item) => item.text).join(' '), segments: ordered, highlights: closed, duration };
}
