import { authStore } from "$lib/stores/auth";
import {
	BACKLOG_LIMIT_BYTES,
	advertisesStream,
	encodePcmPacket,
	MAX_PACKET_SAMPLES,
	PcmSequencer,
	readStreamAck,
	type LivePreviewMessage,
	type LiveSourceName,
	type LiveStreamParams,
	type LiveTranscriptSegment,
} from "$lib/services/live-stream-protocol";

export type { LivePreviewMessage, LiveSourceName, LiveStreamParams, LiveTranscriptSegment } from "$lib/services/live-stream-protocol";

function getAccessToken(): string {
	let token = "";
	authStore.subscribe((s) => (token = s.accessToken))();
	return token;
}

export function getLiveHintsWsUrl(): string {
	const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
	return `${protocol}//${window.location.host}/api/live-hints/ws`;
}

const SOURCE_TAGS: Record<'mic' | 'tab', number> = { mic: 1, tab: 2 };

/** Control frames and the server acknowledgement for each. */
export type LiveControl = 'pause' | 'resume' | 'stop';
const CONTROL_ACK: Record<LiveControl, string> = { pause: 'paused', resume: 'resumed', stop: 'stopped' };
const NEGOTIATION_TIMEOUT_MS = 10_000;
const CONTROL_TIMEOUT_MS = 5_000;
const LEGACY_STOP_TIMEOUT_MS = 25_000;

export type LiveSessionMode =
	| { kind: 'legacy' }
	| { kind: 'stream'; params: LiveStreamParams };

/** Negotiation or control failure with the server's error code when present. */
export class LiveNegotiationError extends Error {
	readonly code: string;

	constructor(code: string, message = code) {
		super(message);
		this.name = 'LiveNegotiationError';
		this.code = code;
	}
}

export interface LiveStreamClosed {
	code: number;
	reason: string;
	wasClean: boolean;
}

export class LiveHintsClient {
	private ws: WebSocket | null = null;
	private reconnectAttempts = 0;
	private maxReconnectAttempts = 3;
	private lastConfig?: { templateKey: string; contextText: string; hintsEnabled?: boolean };
	private lastBrief?: { goal?: string; offering?: string; red_lines?: string; known_objections?: string };
	/** Claims inbound JSON before the regular dispatch (negotiation, control acks). */
	private interceptor: ((data: Record<string, unknown>) => boolean) | null = null;
	/** v2 never reconnects; set as soon as the client opts into pcm_stream_v2. */
	private noReconnect = false;
	private closedByUser = false;
	private streamParams: LiveStreamParams | null = null;
	private legacyCaptureTiming = false;
	private legacyStopping = false;
	private rejectLegacyStop: (() => void) | null = null;
	private sequencer = new PcmSequencer();

	onTranscript: (segment: LiveTranscriptSegment) => void = () => {};
	onPreview: (preview: LivePreviewMessage) => void = () => {};
	onHints: (hints: Record<string, unknown>[]) => void = () => {};
	onError: (error: Record<string, unknown>) => void = () => {};
	onStatus: (status: Record<string, unknown>) => void = () => {};
	onReconnecting: () => void = () => {};
	onReconnectFailed: () => void = () => {};
	onFeedbackAck: (ack: { hint_id: string; status: string }) => void = () => {};
	/** v2: the socket closed without a client disconnect (interruption). */
	onStreamClosed: (info: LiveStreamClosed) => void = () => {};
	/** v2: the send backlog exceeded 64 KiB; capture must stop. */
	onBacklog: (bytes: number) => void = () => {};

	get stream(): LiveStreamParams | null {
		return this.streamParams;
	}

	connect(token: string): Promise<void> {
		const wsUrl = getLiveHintsWsUrl();
		this.ws = new WebSocket(wsUrl);
		this.ws.binaryType = 'arraybuffer';
		this.closedByUser = false;
		this.legacyCaptureTiming = false;

		return new Promise((resolve, reject) => {
			if (!this.ws) {
				reject(new Error("WebSocket creation failed"));
				return;
			}

			let authed = false;

			this.ws.onopen = () => {
				this.ws?.send(JSON.stringify({ type: "auth", token, protocol: 1 }));
			};

			this.ws.onerror = () => {
				if (!authed) {
					reject(new Error("WebSocket connection error"));
				}
			};

			this.ws.onmessage = (event) => {
				if (typeof event.data !== 'string') return;
				try {
					const data = JSON.parse(event.data);
					if (this.interceptor?.(data)) return;
					if (!authed) {
						if (data.type === "auth_ok") {
							authed = true;
							this.reconnectAttempts = 0;
							resolve();
						}
						return;
					}
					switch (data.type) {
						case "transcript":
							this.onTranscript(data);
							break;
						case "preview":
							this.onPreview(data);
							break;
						case "hint":
							this.onHints([data]);
							break;
						case "hints":
							this.onHints(data.hints ?? data);
							break;
						case "error":
							this.onError(data);
							break;
						case "status":
							if (data.legacy_capture_timing === true) this.legacyCaptureTiming = true;
							this.onStatus(data);
							break;
						case "feedback_ack":
							this.onFeedbackAck(data);
							break;
					}
				} catch {
					/* malformed JSON — skip */
				}
			};

			this.ws.onclose = (event) => {
				if (!authed) {
					reject(new Error(`Live-hints auth failed (code ${event.code})`));
					return;
				}
				this.interceptor = null;
				if (this.legacyStopping) {
					this.rejectLegacyStop?.();
					return;
				}
				if (this.noReconnect || this.closedByUser) {
					if (!this.closedByUser) {
						this.onStreamClosed({ code: event.code, reason: event.reason, wasClean: event.wasClean });
					}
					return;
				}
				if (this.reconnectAttempts < this.maxReconnectAttempts) {
					this.reconnect();
				}
			};
		});
	}

	sendConfig(templateKey: string, contextText: string, hintsEnabled = true): void {
		this.lastConfig = { templateKey, contextText, hintsEnabled };
		this.ws?.send(
			JSON.stringify({
				type: "session_config",
				template_key: templateKey,
				context_text: contextText,
				hints_enabled: hintsEnabled,
			}),
		);
	}

	/** Opt into pcm_stream_v2 only after the server advertises it; otherwise use MediaRecorder. */
	async startSession(
		templateKey: string,
		contextText: string,
		hintsEnabled = true,
		preferStream = true,
	): Promise<LiveSessionMode> {
		this.sendConfig(templateKey, contextText, hintsEnabled);
		const reply = await this.waitFor("session reply", (data) => data.type === 'status' || data.type === 'error');
		if (reply.type === 'error') {
			throw new LiveNegotiationError(String(reply.code ?? 'error'), String(reply.message ?? reply.code ?? 'error'));
		}
		if (!preferStream || !advertisesStream(reply)) {
			this.legacyCaptureTiming = reply.legacy_capture_timing === true;
			this.onStatus(reply);
			return { kind: 'legacy' };
		}
		this.noReconnect = true;
		this.ws?.send(
			JSON.stringify({
				type: "session_config",
				template_key: templateKey,
				context_text: contextText,
				hints_enabled: hintsEnabled,
				audio_protocol: "pcm_stream_v2",
			}),
		);
		const ack = await this.waitFor("v2 acknowledgement", (data) => data.type === 'status' || data.type === 'error');
		if (ack.type === 'error') {
			throw new LiveNegotiationError(String(ack.code ?? 'error'), String(ack.message ?? ack.code ?? 'error'));
		}
		const params = readStreamAck(ack);
		if (!params) {
			throw new LiveNegotiationError('bad_ack', 'Server did not confirm pcm_stream_v2');
		}
		this.streamParams = params;
		this.sequencer.reset();
		this.onStatus(ack);
		return { kind: 'stream', params };
	}

	/** Resolve with the first inbound message the predicate accepts. */
	private waitFor(
		what: string,
		accept: (data: Record<string, unknown>) => boolean,
		timeoutMs = NEGOTIATION_TIMEOUT_MS,
	): Promise<Record<string, unknown>> {
		return new Promise((resolve, reject) => {
			const previous = this.interceptor;
			const finish = () => {
				clearTimeout(timer);
				if (this.interceptor === claim) this.interceptor = previous;
			};
			const claim = (data: Record<string, unknown>): boolean => {
				if (!accept(data)) return false;
				finish();
				resolve(data);
				return true;
			};
			const timer = setTimeout(() => {
				finish();
				reject(new LiveNegotiationError('timeout', `Timed out waiting for ${what}`));
			}, timeoutMs);
			this.interceptor = claim;
		});
	}

	/** Legacy stop uses the same frame but confirms the window queue's outcome. */
	control(type: LiveControl): Promise<void> {
		const socket = this.ws;
		if (!socket || socket.readyState !== WebSocket.OPEN) {
			return Promise.reject(new LiveNegotiationError('closed'));
		}
		const legacyStop = type === 'stop' && this.streamParams === null;
		if (legacyStop) this.legacyStopping = true;
		const ackType = CONTROL_ACK[type];
		return new Promise((resolve, reject) => {
			const previous = this.interceptor;
			const finish = () => {
				clearTimeout(timer);
				if (this.interceptor === claim) this.interceptor = previous;
				if (legacyStop) this.rejectLegacyStop = null;
			};
			const claim = (data: Record<string, unknown>): boolean => {
				if (data.type === ackType) {
					finish();
					if (legacyStop && data.incomplete !== false) {
						reject(new LiveNegotiationError('incomplete'));
					} else {
						resolve();
					}
					return true;
				}
				// An ASR error is not the legacy barrier reply; later chunks can still commit.
				if (data.type === 'error' && (!legacyStop || data.code === 'unknown_type')) {
					finish();
					reject(new LiveNegotiationError(String(data.code ?? 'error'), String(data.message ?? data.code ?? 'error')));
					return true;
				}
				return false;
			};
			const timer = setTimeout(() => {
				finish();
				reject(new LiveNegotiationError('timeout', `Timed out waiting for ${ackType}`));
			}, legacyStop ? LEGACY_STOP_TIMEOUT_MS : CONTROL_TIMEOUT_MS);
			this.interceptor = claim;
			if (legacyStop) {
				this.rejectLegacyStop = () => {
					finish();
					reject(new LiveNegotiationError('closed'));
				};
			}
			try {
				socket.send(JSON.stringify({ type }));
			} catch (err) {
				finish();
				reject(err);
			}
		});
	}

	/** Send [tag][u32 LE seq][PCM16]. Each source restarts at zero per epoch. Return false on disconnect or backlog. */
	sendPcmPacket(source: LiveSourceName, samples: Int16Array): boolean {
		if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
		if (this.ws.bufferedAmount > BACKLOG_LIMIT_BYTES) {
			this.onBacklog(this.ws.bufferedAmount);
			return false;
		}
		// Validate before touching the sequencer: a rejected packet must not
		// consume a sequence number (the wire would see a gap).
		const tag = source === 'mic' ? 1 : 2;
		if (samples.length < 1 || samples.length > MAX_PACKET_SAMPLES) {
			throw new RangeError(`PCM packet must carry 1..${MAX_PACKET_SAMPLES} samples, got ${samples.length}`);
		}
		const seq = this.sequencer.nextSeq(tag);
		this.ws.send(encodePcmPacket(tag, seq, samples));
		return true;
	}

	/** Start a new epoch after `resumed`: sequences restart at 0. */
	beginEpoch(): void {
		this.sequencer.reset();
	}

	sendBriefUpdate(brief: { goal?: string; offering?: string; red_lines?: string; known_objections?: string }): void {
		this.lastBrief = brief;
		this.ws?.send(
			JSON.stringify({
				type: "brief_update",
				...brief,
			}),
		);
	}

	sendHintFeedback(hintId: string, rating: "like" | "dislike"): void {
		this.ws?.send(
			JSON.stringify({
				type: "hint_feedback",
				hint_id: hintId,
				rating: rating,
			}),
		);
	}

	sendAudioChunk(audio: ArrayBuffer | Uint8Array, source: "mic" | "tab", origin?: number): void {
		if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
			throw new LiveNegotiationError('closed');
		}
		const bytes = audio instanceof Uint8Array ? audio : new Uint8Array(audio);
		if (bytes.length === 0) return;
		const framed = new Uint8Array(bytes.length + 1);
		framed[0] = SOURCE_TAGS[source];
		framed.set(bytes, 1);
		if (this.legacyCaptureTiming && origin !== undefined) {
			this.ws.send(JSON.stringify({ type: "legacy_capture_timing", source, origin }));
		}
		this.ws.send(framed);
	}

	disconnect(): void {
		this.reconnectAttempts = this.maxReconnectAttempts;
		this.closedByUser = true;
		this.ws?.close();
		this.ws = null;
	}

	reconnect(): void {
		if (this.reconnectAttempts >= this.maxReconnectAttempts) {
			this.onReconnectFailed();
			return;
		}

		this.onReconnecting();
		const delay = Math.pow(2, this.reconnectAttempts) * 1000;
		this.reconnectAttempts++;

		setTimeout(() => {
			if (this.closedByUser || this.legacyStopping) return;
			const token = getAccessToken();
			if (token) {
				this.connect(token).then(() => {
					if (this.lastConfig) this.sendConfig(this.lastConfig.templateKey, this.lastConfig.contextText, this.lastConfig.hintsEnabled ?? true);
					if (this.lastBrief) this.sendBriefUpdate(this.lastBrief);
				}).catch(() => {
					this.onError({ message: "Reconnection failed" });
				});
			} else {
				this.onError({ message: "No auth token for reconnection" });
			}
		}, delay);
	}
}
