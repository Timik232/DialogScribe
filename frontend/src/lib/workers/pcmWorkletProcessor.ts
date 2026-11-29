/**
 * AudioWorklet processor for Live `pcm_stream_v2`: one node instance per
 * source (option `source`: 1 = mic, 2 = tab). Downmixes, resamples the
 * context rate to 16 kHz with persistent filter state and posts Int16 packets
 * of `packetSamples` samples. Output buffers are always silence: captured
 * audio is never echoed to the speakers.
 *
 * Messages in:  {type:'start'} reset the epoch and begin streaming.
 *                {type:'flush'} emit the trailing partial packet, then
 *                {type:'flushed'} and pause (input is discarded until start).
 * Messages out: {type:'packet', samples:Int16Array}
 *               {type:'flushed'}
 */
import { StreamingResampler } from '../audio/resampler.ts';
import { splitPcmPackets } from '../services/live-stream-protocol.ts';

// lib.dom has no AudioWorklet globals yet; they exist in every worklet scope.
declare class AudioWorkletProcessor {
	readonly port: MessagePort;
}

declare const sampleRate: number;
declare function registerProcessor(name: string, ctor: new (options: AudioWorkletNodeOptions) => AudioWorkletProcessor): void;

type Processor = AudioWorkletProcessor & { process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean };

interface ProcessorOptions {
	source?: number;
	packetSamples?: number;
}

interface PacketMessage {
	type: 'packet';
	samples: Int16Array;
}

function concat(a: Int16Array, b: Int16Array): Int16Array {
	const out = new Int16Array(a.length + b.length);
	out.set(a, 0);
	out.set(b, a.length);
	return out;
}

class PcmStreamProcessor extends AudioWorkletProcessor implements Processor {
	private readonly source: number;
	private readonly packetSamples: number;
	private resampler: StreamingResampler | null = null;
	private pending: Int16Array = new Int16Array(0);
	private running = false;

	constructor(options: AudioWorkletNodeOptions) {
		super();
		const opts = (options.processorOptions ?? {}) as ProcessorOptions;
		this.source = opts.source ?? 1;
		this.packetSamples = Math.min(Math.max(1, opts.packetSamples ?? 1600), 1600);
		this.port.onmessage = (event: MessageEvent) => this.onMessage(event.data);
	}

	private onMessage(data: unknown): void {
		const type = (data as { type?: string } | null)?.type;
		if (type === 'start') {
			this.running = true;
			this.pending = new Int16Array(0);
			this.resampler?.reset();
		} else if (type === 'flush') {
			this.running = false;
			const tail = this.resampler ? this.resampler.flush() : new Int16Array(0);
			if (tail.length) this.pending = concat(this.pending, tail);
			// A 44.1 kHz tail can push the buffer past packetSamples: emit it as
			// consecutive wire-sized packets, then acknowledge.
			for (const packet of splitPcmPackets(this.pending, this.packetSamples)) this.post(packet);
			this.pending = new Int16Array(0);
			this.port.postMessage({ type: 'flushed' });
		}
	}

	/** Copy first: transferring detaches the source buffer, which `pending` shares. */
	private post(samples: Int16Array): void {
		const copy = samples.slice();
		const message: PacketMessage = { type: 'packet', samples: copy };
		this.port.postMessage(message, [copy.buffer as ArrayBuffer]);
	}

	process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
		for (const output of outputs) {
			for (const channel of output) channel.fill(0);
		}
		if (!this.running) return true;
		const input = inputs[0];
		if (!input || input.length === 0 || input[0].length === 0) return true;
		if (!this.resampler) this.resampler = new StreamingResampler(sampleRate);
		const pcm = this.resampler.process(input);
		if (pcm.length === 0) return true;
		this.pending = this.pending.length ? concat(this.pending, pcm) : pcm;
		while (this.pending.length >= this.packetSamples) {
			this.post(this.pending.subarray(0, this.packetSamples));
			this.pending = this.pending.slice(this.packetSamples);
		}
		return true;
	}
}

registerProcessor('pcm-stream-processor', PcmStreamProcessor);
