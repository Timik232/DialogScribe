import type { TranscriptionResult, TranscriptionSegment } from "../stores/transcription";

/**
 * Presentation of the transcript fed to the summary LLM on the /analysis
 * page. The choice only changes the `text` sent to the summary job; the
 * stored transcript, chat, mindmap and insights keep using the plain text.
 *
 * Availability is derived from the transcript's actual segments, not from
 * `segments.length` alone: plain STT ("none" mode) synthesizes a single
 * segment spanning the whole recording, which must not offer timestamps.
 * When the store carries the explicit `synthetic_whole_file` indication it
 * decides; legacy payloads without it fall back to a conservative shape
 * check (one segment, 0..duration, no speaker, text identical to the full
 * transcript).
 */

export type SummaryLayout = "plain" | "timestamps" | "diarization";

export const SUMMARY_LAYOUT_LABELS: Record<SummaryLayout, string> = {
	plain: "Чистый текст",
	timestamps: "С таймкодами",
	diarization: "С диаризацией",
};

const WHOLE_FILE_TOLERANCE_S = 0.001;

function isUsableSegment(seg: unknown): seg is TranscriptionSegment {
	if (typeof seg !== "object" || seg === null) return false;
	const s = seg as Record<string, unknown>;
	return (
		typeof s.text === "string" &&
		typeof s.start === "number" &&
		typeof s.end === "number" &&
		Number.isFinite(s.start) &&
		Number.isFinite(s.end) &&
		s.start >= 0 &&
		s.end >= s.start
	);
}

/** The single whole-recording placeholder segment plain STT synthesizes. */
function isSyntheticWholeFileSegment(result: TranscriptionResult): boolean {
	const { segments, duration, text } = result;
	if (!Array.isArray(segments) || segments.length !== 1) return false;
	const seg = segments[0];
	if (!isUsableSegment(seg)) return false;
	if (seg.speaker) return false;
	if (Math.abs(seg.start) > WHOLE_FILE_TOLERANCE_S) return false;
	if (typeof duration !== "number" || !Number.isFinite(duration)) return false;
	if (Math.abs(seg.end - duration) > WHOLE_FILE_TOLERANCE_S) return false;
	return seg.text.trim() === text.trim();
}

/** True when segments carry genuine per-utterance timing (not the whole-file placeholder). */
export function hasRealTimedSegments(result: TranscriptionResult | null | undefined): boolean {
	if (!result || !Array.isArray(result.segments) || result.segments.length === 0) return false;
	if (!result.segments.every(isUsableSegment)) return false;
	if (typeof result.synthetic_whole_file === "boolean") return !result.synthetic_whole_file;
	return !isSyntheticWholeFileSegment(result);
}

export function hasSpeakerLabels(result: TranscriptionResult | null | undefined): boolean {
	if (!result || !Array.isArray(result.segments)) return false;
	return result.segments.some(
		(seg) => typeof seg?.speaker === "string" && seg.speaker.trim() !== "",
	);
}

/** Layouts the current transcript can actually offer; plain is always available. */
export function availableSummaryLayouts(
	result: TranscriptionResult | null | undefined,
): SummaryLayout[] {
	const layouts: SummaryLayout[] = ["plain"];
	if (hasRealTimedSegments(result)) layouts.push("timestamps");
	if (hasSpeakerLabels(result)) layouts.push("diarization");
	return layouts;
}

/** The requested layout if the transcript supports it, otherwise plain. */
export function resolveSummaryLayout(
	result: TranscriptionResult | null | undefined,
	requested: SummaryLayout | string | null | undefined,
): SummaryLayout {
	if (
		(requested === "timestamps" || requested === "diarization" || requested === "plain") &&
		availableSummaryLayouts(result).includes(requested)
	) {
		return requested;
	}
	return "plain";
}

/** Same `m:ss` / `h:mm:ss` shape as the transcribe and autoflow pages. */
export function formatTimestamp(seconds: number): string {
	if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
	const h = Math.floor(seconds / 3600);
	const m = Math.floor((seconds % 3600) / 60);
	const s = Math.floor(seconds % 60);
	if (h > 0) {
		return `${h}:${m.toString().padStart(2, "0")}:${s.toString().padStart(2, "0")}`;
	}
	return `${m}:${s.toString().padStart(2, "0")}`;
}

function plainText(result: TranscriptionResult): string {
	if (typeof result.text === "string" && result.text !== "") return result.text;
	if (!Array.isArray(result.segments)) return "";
	return result.segments
		.filter(isUsableSegment)
		.map((seg) => seg.text)
		.filter((text) => text.trim() !== "")
		.join(" ");
}

function displaySpeaker(
	seg: TranscriptionSegment,
	speakerNames: Record<string, string> | undefined,
): string | null {
	if (typeof seg.speaker !== "string" || seg.speaker.trim() === "") return null;
	const mapped = speakerNames?.[seg.speaker];
	return typeof mapped === "string" && mapped.trim() !== "" ? mapped : seg.speaker;
}

/**
 * Build the `text` sent to the summary job for the chosen layout, preserving
 * utterance contents and order. Malformed or metadata-poor data falls back
 * to the plain text rather than inventing timestamps or speakers.
 */
export function formatSummaryInput(
	result: TranscriptionResult | null | undefined,
	layout: SummaryLayout | string | null | undefined,
): string {
	if (!result) return "";
	const effective = resolveSummaryLayout(result, layout);
	if (effective === "plain") return plainText(result);
	if (!Array.isArray(result.segments)) return plainText(result);

	const lines: string[] = [];
	for (const seg of result.segments) {
		if (!isUsableSegment(seg) || seg.text.trim() === "") continue;
		if (effective === "timestamps") {
			lines.push(`[${formatTimestamp(seg.start)} – ${formatTimestamp(seg.end)}] ${seg.text}`);
		} else {
			// diarization: speaker-only, no timestamps; unlabeled segments stay bare.
			const speaker = displaySpeaker(seg, result.speaker_names);
			lines.push(speaker ? `${speaker}: ${seg.text}` : seg.text);
		}
	}
	return lines.length > 0 ? lines.join("\n") : plainText(result);
}

function textFingerprint(text: string): string {
	let h = 0x811c9dc5;
	for (let i = 0; i < text.length; i++) {
		h ^= text.charCodeAt(i);
		h = Math.imul(h, 0x01000193) >>> 0;
	}
	return `${text.length}:${h.toString(16)}`;
}

export function summarySourceFingerprint(result: TranscriptionResult, layout: SummaryLayout): string {
	const source = textFingerprint(result.text);
	if (layout === "plain") return source;
	// Visible timecodes round to seconds; the source identity must keep exact bounds.
	const segments = result.segments.map((seg) => [seg.start, seg.end, seg.text, seg.speaker]);
	const context = JSON.stringify([layout, segments, formatSummaryInput(result, layout)]);
	return `${source}/${textFingerprint(context)}`;
}
