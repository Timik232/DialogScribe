import type { TranscriptionSegment } from '$lib/stores/transcription';

export function speakerPrefixedText(
	segments: TranscriptionSegment[],
	fullText: string,
	names: Record<string, string>
): string {
	if (!segments.some((segment) => segment.speaker)) return fullText;
	return segments
		.map((segment) => {
			const speaker = segment.speaker ? names[segment.speaker] ?? segment.speaker : '';
			return speaker ? `${speaker}: ${segment.text}` : segment.text;
		})
		.join('\n');
}
