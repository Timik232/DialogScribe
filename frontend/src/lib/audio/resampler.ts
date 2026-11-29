/**
 * Streaming downmix + polyphase resampler to 16 kHz PCM16.
 *
 * Pure logic: no DOM, no WebAudio globals, erasable TypeScript only, so the
 * same module runs inside the AudioWorklet processor and under `node --test`.
 *
 * Rational rate change: g = gcd(Fin, 16000), L = 16000/g, M = Fin/g.
 * Output sample m sits at input time m*M/L. It is produced as soon as input
 * sample q = floor(m*M/L) + D is available (lookahead D = (TAPS-1)/2), so the
 * filter state persists across 128-sample worklet blocks and `flush()` (which
 * pads D zeros) brings the total to exactly ceil(N_in*L/M) samples.
 */
export const TARGET_RATE = 16000;

/** Taps per polyphase phase. Odd, so the lookahead is an integer. */
const TAPS = 65;
const LOOKAHEAD = (TAPS - 1) / 2;
const KAISER_BETA = 8;

function gcd(a: number, b: number): number {
	while (b !== 0) {
		const t = a % b;
		a = b;
		b = t;
	}
	return a;
}

function besselI0(x: number): number {
	let sum = 1;
	let term = 1;
	for (let k = 1; k <= 60; k++) {
		term *= (x / 2) ** 2 / (k * k);
		sum += term;
		if (term < 1e-18 * sum) break;
	}
	return sum;
}

/** Phase-major polyphase matrix: H[p * TAPS + t] = h[p + t*L]. */
function buildPhases(l: number, m: number): Float32Array {
	const n = TAPS * l;
	const winCentre = (n - 1) / 2;
	// The sinc must be centred on LOOKAHEAD input samples exactly, i.e. on a
	// multiple of L; otherwise phases carry a fractional group delay.
	const sincCentre = LOOKAHEAD * l;
	const cutoff = 1 / (2 * Math.max(l, m));
	const denom = besselI0(KAISER_BETA);
	const h = new Float64Array(n);
	for (let i = 0; i < n; i++) {
		const u = i - sincCentre;
		const arg = Math.PI * 2 * cutoff * u;
		const sinc = arg === 0 ? 1 : Math.sin(arg) / arg;
		const r = (i - winCentre) / winCentre;
		const w = besselI0(KAISER_BETA * Math.sqrt(Math.max(0, 1 - r * r))) / denom;
		h[i] = (l / m) * sinc * w;
	}
	const phases = new Float32Array(n);
	for (let p = 0; p < l; p++) {
		for (let t = 0; t < TAPS; t++) phases[p * TAPS + t] = h[p + t * l];
		// Exact unit DC gain per phase: no amplitude drift between phases.
		let sum = 0;
		for (let t = 0; t < TAPS; t++) sum += phases[p * TAPS + t];
		if (sum !== 0) {
			const inv = 1 / sum;
			for (let t = 0; t < TAPS; t++) phases[p * TAPS + t] *= inv;
		}
	}
	return phases;
}

function toInt16(v: number): number {
	const s = v < -1 ? -1 : v > 1 ? 1 : v;
	return Math.round(s * 32767);
}

export class StreamingResampler {
	readonly inputRate: number;
	readonly targetRate: number;
	private readonly l: number;
	private readonly m: number;
	private readonly passthrough: boolean;
	private readonly phases: Float32Array | null;
	/** Mono input history; sample i of `x` has global index xStart + i. */
	private x = new Float32Array(TAPS - 1);
	private xStart = -(TAPS - 1);
	private received = 0;
	private outIndex = 0;
	private channels = 0;

	constructor(inputRate: number, targetRate: number = TARGET_RATE) {
		if (!(inputRate > 0) || !Number.isFinite(inputRate)) {
			throw new RangeError('inputRate must be a positive finite number');
		}
		this.inputRate = inputRate;
		this.targetRate = targetRate;
		const inRate = Math.round(inputRate);
		const outRate = Math.round(targetRate);
		const g = gcd(inRate, outRate);
		this.l = outRate / g;
		this.m = inRate / g;
		this.passthrough = this.l === 1 && this.m === 1;
		this.phases = this.passthrough ? null : buildPhases(this.l, this.m);
	}

	/** Mono downmix (channel average) of a planar block. */
	private downmix(inputs: Float32Array[], out: Float32Array, offset: number): number {
		const frames = inputs[0].length;
		const channels = inputs.length;
		if (channels !== this.channels) {
			// Channel count changed: restart the filter on the new layout.
			this.channels = channels;
			this.reset();
		}
		if (channels === 1) {
			out.set(inputs[0], offset);
			return frames;
		}
		for (let i = 0; i < frames; i++) {
			let acc = 0;
			for (let c = 0; c < channels; c++) acc += inputs[c][i];
			out[offset + i] = acc / channels;
		}
		return frames;
	}

	private append(inputs: Float32Array[]): number {
		const frames = inputs[0].length;
		const merged = new Float32Array(this.x.length + frames);
		merged.set(this.x, 0);
		this.downmix(inputs, merged, this.x.length);
		this.x = merged;
		this.received += frames;
		return frames;
	}

	private pump(flushing: boolean): Int16Array {
		const { l, m, phases } = this;
		if (!phases) return new Int16Array(0);
		const cap = Math.ceil((this.x.length * l) / m) + 2;
		const out = new Int16Array(cap);
		let count = 0;
		for (;;) {
			const n = this.outIndex * m;
			if (flushing && n >= this.received * l) break;
			const base = Math.floor(n / l);
			const q = base + LOOKAHEAD;
			if (q >= this.xStart + this.x.length) break;
			const ph = (n - base * l) * TAPS;
			const off = q - this.xStart;
			let acc = 0;
			for (let t = 0; t < TAPS; t++) acc += phases[ph + t] * this.x[off - t];
			out[count++] = toInt16(acc);
			this.outIndex++;
		}
		return count === cap ? out : out.subarray(0, count);
	}

	/** Drop history that no future output can reference. */
	private trim(): void {
		const keepFrom = Math.floor((this.outIndex * this.m) / this.l) + LOOKAHEAD - (TAPS - 1);
		const drop = keepFrom - this.xStart;
		if (drop > 0) {
			this.x = this.x.slice(drop);
			this.xStart = keepFrom;
		}
	}

	/** Feed one planar block; returns whatever output samples became available. */
	process(inputs: Float32Array[]): Int16Array {
		if (inputs.length === 0 || inputs[0].length === 0) return new Int16Array(0);
		if (this.passthrough) {
			const mono = new Float32Array(inputs[0].length);
			this.downmix(inputs, mono, 0);
			this.received += mono.length;
			const out = new Int16Array(mono.length);
			for (let i = 0; i < mono.length; i++) out[i] = toInt16(mono[i]);
			return out;
		}
		this.append(inputs);
		const out = this.pump(false);
		this.trim();
		return out;
	}

	/**
	 * Emit the tail so the total reaches ceil(received*L/M). Pads D zeros and
	 * removes them again, so the stream can continue afterwards.
	 */
	flush(): Int16Array {
		if (this.passthrough || this.received === 0) return new Int16Array(0);
		const before = this.x.length;
		const padded = new Float32Array(before + LOOKAHEAD);
		padded.set(this.x, 0);
		this.x = padded;
		const out = this.pump(true);
		this.x = this.x.subarray(0, before);
		this.trim();
		return out;
	}

	/** Forget all history (new capture epoch). Counters restart from zero. */
	reset(): void {
		this.x = new Float32Array(TAPS - 1);
		this.xStart = -(TAPS - 1);
		this.received = 0;
		this.outIndex = 0;
	}

	/** Input samples accepted so far in this epoch. */
	get inputSamples(): number {
		return this.received;
	}
}
