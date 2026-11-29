/**
 * Main-thread loader for the PCM stream AudioWorklet (`pcm_stream_v2` only).
 *
 * One AudioContext hosts one AudioWorkletNode per capture source. Each node
 * posts framed Int16 packets; `drain()` asks every node for its trailing
 * partial packet and resolves once all of them acknowledged, so the caller can
 * send a pause/stop control frame after the last audio frame. Nothing is ever
 * routed audible: node -> zero-gain -> destination only keeps the worklet
 * pulling, and the processor writes silence to its outputs.
 */
/// <reference types="vite/client" />
import workletUrl from './pcmWorkletProcessor?worker&url';
import { MAX_PACKET_SAMPLES, SOURCE_TAGS, type LiveSourceName } from '../services/live-stream-protocol.ts';

const PROCESSOR_NAME = 'pcm-stream-processor';
const DRAIN_TIMEOUT_MS = 1500;

export type PcmCaptureErrorCode = 'unsupported' | 'worklet_load' | 'context';

export class PcmCaptureError extends Error {
	readonly code: PcmCaptureErrorCode;

	constructor(code: PcmCaptureErrorCode, message: string) {
		super(message);
		this.name = 'PcmCaptureError';
		this.code = code;
	}
}

/** The audio tail could not be flushed: the result is incomplete. */
export class LiveDrainError extends Error {
	readonly code = 'drain_timeout' as const;

	constructor(message = 'Audio tail was not flushed before the deadline') {
		super(message);
		this.name = 'LiveDrainError';
	}
}

export interface PcmStreamCaptureOptions {
	maxPacketSamples: number;
	/** Called for every packet, in capture order, on the main thread. */
	onPacket: (source: LiveSourceName, samples: Int16Array) => void;
	/** All capture tracks ended externally (user stopped sharing); the tail was flushed. */
	onEnded?: () => void;
	/** A track ended but its tail could not be flushed: the result is incomplete. */
	onDrainFailed?: (source: LiveSourceName) => void;
}

interface SourceNode {
	source: LiveSourceName;
	stream: MediaStream;
	node: AudioWorkletNode;
	gain: GainNode;
	input: MediaStreamAudioSourceNode;
}

interface WorkletMessage {
	type: 'packet' | 'flushed';
	samples?: Int16Array;
}

export class PcmStreamCapture {
	private readonly ctx: AudioContext;
	private readonly nodes = new Map<LiveSourceName, SourceNode>();
	private readonly options: PcmStreamCaptureOptions;
	private flushWaiters = new Set<(source: LiveSourceName) => void>();
	private halted = false;

	private constructor(ctx: AudioContext, options: PcmStreamCaptureOptions) {
		this.ctx = ctx;
		this.options = options;
	}

	/** Create the context, load the worklet and attach one node per stream. */
	static async create(
		streams: Partial<Record<LiveSourceName, MediaStream>>,
		options: PcmStreamCaptureOptions
	): Promise<PcmStreamCapture> {
		const Ctx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
		if (!Ctx) throw new PcmCaptureError('unsupported', 'AudioContext');
		const ctx = new Ctx();
		try {
			if (typeof AudioWorkletNode === 'undefined' || !ctx.audioWorklet) {
				throw new PcmCaptureError('unsupported', 'AudioWorklet');
			}
			await ctx.audioWorklet.addModule(workletUrl);
			const capture = new PcmStreamCapture(ctx, options);
			for (const name of ['mic', 'tab'] as const) {
				const stream = streams[name];
				if (stream) capture.attach(name, stream);
			}
			await ctx.resume();
			for (const node of capture.nodes.values()) node.node.port.postMessage({ type: 'start' });
			return capture;
		} catch (err) {
			void ctx.close();
			for (const stream of Object.values(streams)) stream?.getTracks().forEach((t) => t.stop());
			if (err instanceof PcmCaptureError) throw err;
			throw new PcmCaptureError('worklet_load', err instanceof Error ? err.message : String(err));
		}
	}

	private attach(name: LiveSourceName, stream: MediaStream): void {
		const packetSamples = Math.min(Math.max(1, this.options.maxPacketSamples), MAX_PACKET_SAMPLES);
		const input = this.ctx.createMediaStreamSource(stream);
		const node = new AudioWorkletNode(this.ctx, PROCESSOR_NAME, {
			numberOfInputs: 1,
			numberOfOutputs: 1,
			outputChannelCount: [1],
			processorOptions: { source: SOURCE_TAGS[name], packetSamples }
		});
		const gain = this.ctx.createGain();
		gain.gain.value = 0;
		input.connect(node);
		node.connect(gain);
		gain.connect(this.ctx.destination);
		node.port.onmessage = (event: MessageEvent<WorkletMessage>) => this.onMessage(name, event.data);
		for (const track of stream.getAudioTracks()) {
			track.addEventListener('ended', () => this.endTrack(name), { once: true });
		}
		this.nodes.set(name, { source: name, stream, node, gain, input });
	}

	private onMessage(name: LiveSourceName, message: WorkletMessage): void {
		if (message.type === 'packet' && message.samples) {
			this.options.onPacket(name, message.samples);
		} else if (message.type === 'flushed') {
			// The node is paused now; it only restarts through resume().
			for (const waiter of this.flushWaiters) waiter(name);
		}
	}

	private detach(name: LiveSourceName): void {
		const entry = this.nodes.get(name);
		if (!entry) return;
		this.teardown(entry);
		this.nodes.delete(name);
		if (this.nodes.size === 0 && !this.halted) this.options.onEnded?.();
	}

	/** An input track ended: flush its tail first, then detach. */
	private endTrack(name: LiveSourceName): void {
		if (this.halted || !this.nodes.has(name)) return;
		void this.flushNodes([name]).then(
			() => this.detach(name),
			() => {
				this.options.onDrainFailed?.(name);
				this.detach(name);
			}
		);
	}

	private teardown(entry: SourceNode): void {
		entry.node.port.onmessage = null;
		try {
			entry.node.disconnect();
			entry.gain.disconnect();
			entry.input.disconnect();
		} catch {
			/* already disconnected */
		}
	}

	/**
	 * Flush every node and resolve when each has acknowledged. Rejects with
	 * LiveDrainError on timeout: the caller must treat the result as incomplete
	 * instead of sending a control frame as if the tail were complete.
	 */
	drain(): Promise<void> {
		return this.flushNodes([...this.nodes.keys()]);
	}

	private flushNodes(names: LiveSourceName[]): Promise<void> {
		if (names.length === 0) return Promise.resolve();
		if (this.halted || this.ctx.state === 'closed') return Promise.reject(new LiveDrainError('Audio context is closed'));
		return new Promise<void>((resolve, reject) => {
			const pending = new Set<LiveSourceName>(names);
			const waiter = (source: LiveSourceName) => {
				pending.delete(source);
				if (pending.size === 0) finish(true);
			};
			const finish = (ok: boolean) => {
				clearTimeout(timer);
				this.flushWaiters.delete(waiter);
				if (ok) resolve();
				else reject(new LiveDrainError(`No flushed ack from: ${[...pending].join(', ') || 'none'}`));
			};
			const timer = setTimeout(() => finish(false), DRAIN_TIMEOUT_MS);
			this.flushWaiters.add(waiter);
			for (const name of names) this.nodes.get(name)?.node.port.postMessage({ type: 'flush' });
		});
	}

	/** Begin a new epoch (seq restarts) after the server's `resumed` ack. */
	resume(): void {
		for (const entry of this.nodes.values()) entry.node.port.postMessage({ type: 'start' });
	}

	get isLive(): boolean {
		return !this.halted && this.nodes.size > 0;
	}

	/** Stop everything immediately: no drain, all tracks ended, context closed. */
	halt(): void {
		if (this.halted) return;
		this.halted = true;
		for (const entry of this.nodes.values()) {
			this.teardown(entry);
			entry.stream.getTracks().forEach((t) => t.stop());
		}
		this.nodes.clear();
		void this.ctx.close();
	}
}
