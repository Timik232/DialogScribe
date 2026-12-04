/**
 * Pure wire/logic module for the Live `pcm_stream_v2` protocol: binary packet
 * framing, the per-source sequence counter and the nonpersistent preview
 * reducer. No DOM, erasable TypeScript only (runs under `node --test`).
 *
 * Binary frame (client -> server): [u8 source tag][u32 LE seq][PCM16LE].
 *   source tag: 1 = mic, 2 = tab. seq starts at 0 per source per epoch.
 *   1..1600 samples per packet.
 */
export type LiveSource = 1 | 2;
export type LiveSourceName = 'mic' | 'tab';

export const PCM_STREAM_V2 = 'pcm_stream_v2' as const;
export const MAX_PACKET_SAMPLES = 1600;
export const PACKET_HEADER_BYTES = 5;
/** Client stops capture and closes when the socket backlog exceeds this. */
export const BACKLOG_LIMIT_BYTES = 64 * 1024;
export const SOURCE_TAGS: Record<LiveSourceName, LiveSource> = { mic: 1, tab: 2 };

export function isLiveSource(value: unknown): value is LiveSource {
	return value === 1 || value === 2;
}

export interface LivePreviewWord {
	n: number;
	text: string;
	start: number;
	end: number;
}

export interface LivePreviewMessage {
	type: 'preview';
	source: LiveSource;
	epoch: number;
	words: LivePreviewWord[];
	/**
	 * Pause-commit mode: `words` re-read the source's whole pending buffer, so
	 * they replace that source's draft instead of being appended; an empty
	 * `words` list withdraws it.
	 */
	replace?: boolean;
}

export interface LiveTranscriptSegment {
	text: string;
	speaker: 'user' | 'opponent';
	timestamp: number;
	source?: LiveSource;
	covered_word_n?: number;
	start?: number;
	end?: number;
}

export interface LiveStreamParams {
	packetMs: number;
	maxPacketSamples: number;
}

/** Encode one PCM16LE packet. Throws RangeError on contract violations. */
export function encodePcmPacket(source: LiveSource, seq: number, pcm: Int16Array): Uint8Array<ArrayBuffer> {
	if (!isLiveSource(source)) throw new RangeError('source must be 1 (mic) or 2 (tab)');
	if (!Number.isInteger(seq) || seq < 0 || seq > 0xffffffff) {
		throw new RangeError('seq must be an integer in [0, 2^32)');
	}
	if (pcm.length < 1 || pcm.length > MAX_PACKET_SAMPLES) {
		throw new RangeError(`packet must carry 1..${MAX_PACKET_SAMPLES} samples`);
	}
	const bytes = new Uint8Array(PACKET_HEADER_BYTES + pcm.length * 2);
	const view = new DataView(bytes.buffer);
	bytes[0] = source;
	view.setUint32(1, seq, true);
	for (let i = 0; i < pcm.length; i++) view.setInt16(PACKET_HEADER_BYTES + i * 2, pcm[i], true);
	return bytes;
}

/**
 * Split PCM into consecutive packets of at most `packetSamples` samples:
 * full packets first, then the remainder (1..packetSamples-1). Nothing in,
 * nothing out. The flush path uses it so a trailing buffer can never exceed
 * the wire limit.
 */
export function splitPcmPackets(samples: Int16Array, packetSamples: number): Int16Array[] {
	const size = Math.min(Math.max(1, Math.floor(packetSamples)), MAX_PACKET_SAMPLES);
	const out: Int16Array[] = [];
	for (let offset = 0; offset < samples.length; offset += size) {
		out.push(samples.slice(offset, Math.min(offset + size, samples.length)));
	}
	return out;
}

export interface DecodedPcmPacket {
	source: number;
	seq: number;
	samples: number;
}

/** Read the header of a binary frame (tests and the stub server use it). */
export function decodePcmHeader(bytes: Uint8Array): DecodedPcmPacket {
	if (bytes.length < PACKET_HEADER_BYTES + 2) throw new RangeError('frame too short');
	const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
	return { source: bytes[0], seq: view.getUint32(1, true), samples: (bytes.length - PACKET_HEADER_BYTES) / 2 };
}

/** Per-source sequence counter; an epoch restarts every source at 0. */
export class PcmSequencer {
	private readonly next = new Map<LiveSource, number>();

	nextSeq(source: LiveSource): number {
		const seq = this.next.get(source) ?? 0;
		this.next.set(source, seq + 1);
		return seq;
	}

	reset(): void {
		this.next.clear();
	}
}

export interface PreviewLine {
	source: LiveSource;
	epoch: number;
	words: LivePreviewWord[];
}

export interface LiveStreamState {
	segments: LiveTranscriptSegment[];
	previews: Record<LiveSource, PreviewLine | null>;
	covered: Record<LiveSource, number>;
}

export function initialStreamState(): LiveStreamState {
	return { segments: [], previews: { 1: null, 2: null }, covered: { 1: -1, 2: -1 } };
}

function parseWord(word: unknown): LivePreviewWord | null {
	if (!word || typeof word !== 'object') return null;
	const w = word as Record<string, unknown>;
	if (typeof w.n !== 'number' || !Number.isInteger(w.n) || w.n < 0) return null;
	if (typeof w.text !== 'string' || w.text.length === 0) return null;
	return {
		n: w.n,
		text: w.text,
		start: typeof w.start === 'number' ? w.start : 0,
		end: typeof w.end === 'number' ? w.end : 0
	};
}

/**
 * Apply a preview event: words are appended per source, keeping only words
 * numbered above both the committed floor and the last word already shown.
 * A `replace` preview starts the draft over (the previous draft is dropped
 * and its word numbers no longer matter). Previews never touch `segments`.
 */
export function applyPreview(state: LiveStreamState, message: LivePreviewMessage): LiveStreamState {
	const source = message.source;
	if (!isLiveSource(source)) return state;
	const previous = message.replace ? null : state.previews[source];
	const floor = Math.max(state.covered[source], previous ? previous.words[previous.words.length - 1].n : -1);
	const kept: LivePreviewWord[] = [];
	for (const raw of Array.isArray(message.words) ? message.words : []) {
		const word = parseWord(raw);
		if (word && word.n > floor && (kept.length === 0 || word.n > kept[kept.length - 1].n)) {
			kept.push(word);
		}
	}
	if (kept.length === 0) {
		// A replace preview with nothing to show withdraws the source's draft.
		return message.replace && state.previews[source]
			? { ...state, previews: { ...state.previews, [source]: null } }
			: state;
	}
	return {
		...state,
		previews: {
			...state.previews,
			[source]: { source, epoch: message.epoch, words: previous ? [...previous.words, ...kept] : kept }
		}
	};
}

/**
 * Apply a committed transcript event: append the segment once and drop the
 * preview words of its source that it covers.
 */
export function applyTranscript(state: LiveStreamState, segment: LiveTranscriptSegment): LiveStreamState {
	let next = { ...state, segments: [...state.segments, segment] };
	const source = segment.source;
	if (isLiveSource(source) && typeof segment.covered_word_n === 'number') {
		next = { ...next, covered: { ...next.covered, [source]: Math.max(next.covered[source], segment.covered_word_n) } };
		next = trimPreview(next, source);
	}
	return next;
}

function trimPreview(state: LiveStreamState, source: LiveSource): LiveStreamState {
	const line = state.previews[source];
	if (!line) return state;
	const words = line.words.filter((w) => w.n > state.covered[source]);
	return { ...state, previews: { ...state.previews, [source]: words.length === 0 ? null : { ...line, words } } };
}

/** Drop drafts (all sources or one). Committed segments are untouched. */
export function discardPreviews(state: LiveStreamState, source?: LiveSource): LiveStreamState {
	if (source === undefined) {
		return { ...state, previews: { 1: null, 2: null } };
	}
	return { ...state, previews: { ...state.previews, [source]: null } };
}

/** Text of the previews, for rendering only. */
export function previewText(state: LiveStreamState): Record<LiveSource, string> {
	const text = (line: PreviewLine | null) => (line ? line.words.map((w) => w.text).join(' ') : '');
	return { 1: text(state.previews[1]), 2: text(state.previews[2]) };
}

/** Read the negotiation result out of a server status reply. */
export function readStreamAck(data: Record<string, unknown>): LiveStreamParams | null {
	if (data.protocol !== 2 || data.audio_protocol !== PCM_STREAM_V2) return null;
	const packetMs = Number(data.packet_ms);
	const max = Number(data.max_packet_samples);
	if (!Number.isFinite(packetMs) || packetMs <= 0 || !Number.isFinite(max) || max < 1) return null;
	return {
		packetMs,
		maxPacketSamples: Math.min(Math.floor(max), MAX_PACKET_SAMPLES)
	};
}

export function advertisesStream(data: Record<string, unknown>): boolean {
	return Array.isArray(data.audio_protocols) && data.audio_protocols.includes(PCM_STREAM_V2);
}
