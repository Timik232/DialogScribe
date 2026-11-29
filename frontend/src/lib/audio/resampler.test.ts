import { test } from 'node:test';
import assert from 'node:assert/strict';
import { StreamingResampler } from './resampler.ts';

function sine(rate: number, freq: number, amp: number, n: number, phase = 0): Float32Array {
	const out = new Float32Array(n);
	for (let i = 0; i < n; i++) out[i] = amp * Math.sin((2 * Math.PI * freq * (i + phase)) / rate);
	return out;
}

function blocks(channels: Float32Array[], size: number): Float32Array[][] {
	const out: Float32Array[][] = [];
	const n = channels[0].length;
	for (let i = 0; i < n; i += size) out.push(channels.map((c) => c.subarray(i, i + size)));
	return out;
}

/** Feed planar channels in blocks and return process()+flush() output. */
function run(res: StreamingResampler, signal: Float32Array | Float32Array[], size = 128): Int16Array {
	const parts: Int16Array[] = [];
	for (const block of blocks(Array.isArray(signal) ? signal : [signal], size)) {
		const chunk = res.process(block);
		if (chunk.length) parts.push(chunk);
	}
	const tail = res.flush();
	if (tail.length) parts.push(tail);
	const total = parts.reduce((a, p) => a + p.length, 0);
	const out = new Int16Array(total);
	let off = 0;
	for (const p of parts) {
		out.set(p, off);
		off += p.length;
	}
	return out;
}

function toFloat(pcm: Int16Array): Float64Array {
	const out = new Float64Array(pcm.length);
	for (let i = 0; i < pcm.length; i++) out[i] = pcm[i] / 32767;
	return out;
}

test('48 kHz and 44.1 kHz: duration after flush is within one sample', () => {
	for (const rate of [48000, 44100]) {
		const exact = rate * (16000 / rate);
		const pcm = run(new StreamingResampler(rate), sine(rate, 1000, 0.5, rate));
		assert.ok(Math.abs(pcm.length - exact) <= 1, `${rate}: ${pcm.length} vs ${exact}`);
		assert.equal(pcm.length, 16000);
	}
	// Irregular block sizes give the same count.
	const sig = sine(44100, 440, 0.3, 44100);
	assert.equal(run(new StreamingResampler(44100), sig, 1000).length, 16000);
	assert.equal(run(new StreamingResampler(44100), sig, 128).length, 16000);
	// Short inputs round up to ceil(N*L/M).
	assert.equal(run(new StreamingResampler(44100), sine(44100, 440, 0.3, 128)).length, 47);
	assert.equal(run(new StreamingResampler(48000), sine(48000, 440, 0.3, 333)).length, 111);
});

test('amplitude is preserved in the passband and nothing clips', () => {
	// T=65 puts the transition band at ~0.26-0.37 of the input rate, so only
	// tones well below 6 kHz are asserted for amplitude; all tones for range.
	for (const rate of [48000, 44100]) {
		for (const freq of [300, 1000, 4000, 6000]) {
			for (const amp of [0.5, 0.999]) {
				const n = rate;
				const pcm = run(new StreamingResampler(rate), sine(rate, freq, amp, n));
				const y = toFloat(pcm);
				let maxErr = 0;
				for (let m = 400; m < pcm.length - 400; m++) {
					const tau = (m * rate) / 16000;
					const ref = amp * Math.sin((2 * Math.PI * freq * tau) / rate);
					maxErr = Math.max(maxErr, Math.abs(y[m] - ref));
				}
				assert.ok(maxErr < 0.01, `${rate}/${freq}/${amp}: maxErr=${maxErr}`);
				for (const v of pcm) assert.ok(v >= -32767 && v <= 32767);
			}
		}
	}
});

test('content above 8 kHz is removed before it can alias', () => {
	for (const [rate, freq] of [
		[48000, 20000],
		[44100, 22050]
	] as const) {
		const pcm = run(new StreamingResampler(rate), sine(rate, freq, 0.5, rate));
		let energy = 0;
		for (let m = 400; m < pcm.length - 400; m++) energy += pcm[m] * pcm[m];
		const rms = Math.sqrt(energy / (pcm.length - 800)) / 32767;
		assert.ok(rms < 2e-3, `${rate}/${freq}: rms=${rms}`);
	}
});

test('DC gain is unity in every phase', () => {
	for (const rate of [48000, 44100]) {
		const pcm = run(new StreamingResampler(rate), new Float32Array(rate).fill(0.5));
		for (let m = 400; m < pcm.length - 400; m++) {
			assert.ok(Math.abs(pcm[m] - 0.5 * 32767) <= 1, `${rate}: ${pcm[m]}`);
		}
	}
});

test('channels are averaged, never summed', () => {
	const rate = 48000;
	const left = sine(rate, 1000, 0.5, rate);
	const right = new Float32Array(rate);
	const mono = run(new StreamingResampler(rate), left);
	const same = run(new StreamingResampler(rate), [left, left]);
	const half = run(new StreamingResampler(rate), [left, right]);
	assert.deepEqual(same, mono);
	assert.equal(half.length, mono.length);
	for (let i = 400; i < mono.length - 400; i++) {
		assert.ok(Math.abs(half[i] * 2 - mono[i]) <= 2, `${i}: ${half[i]} vs ${mono[i]}`);
	}
});

test('instances are isolated: one source never leaks into another', () => {
	const rate = 48000;
	const a = new StreamingResampler(rate);
	const b = new StreamingResampler(rate);
	run(a, sine(rate, 1000, 0.9, rate));
	const block = [sine(rate, 1000, 0.5, 128)];
	const outA = a.process(block);
	const outB = b.process(block);
	const outFresh = new StreamingResampler(rate).process(block);
	assert.deepEqual(outB, outFresh);
	assert.notDeepEqual(outA, outFresh);
});

test('output does not depend on how the input is chunked', () => {
	const sig = sine(44100, 1234, 0.6, 20000);
	assert.deepEqual(run(new StreamingResampler(44100), sig, 128), run(new StreamingResampler(44100), sig, 1000));
	assert.deepEqual(run(new StreamingResampler(44100), sig, 128), run(new StreamingResampler(44100), sig, 20000));
});

test('flush is idempotent and the stream can continue after it', () => {
	const res = new StreamingResampler(48000);
	const first = sine(48000, 1000, 0.5, 4800);
	const second = sine(48000, 1000, 0.5, 4800, 4800);
	const a = run(res, first);
	assert.equal(res.flush().length, 0);
	const b = run(res, second);
	assert.equal(a.length + b.length, 3200);
});

test('passthrough at 16 kHz copies the downmix and needs no flush', () => {
	const res = new StreamingResampler(16000);
	const out = res.process([new Float32Array(4).fill(0.5), new Float32Array(4).fill(0.5)]);
	assert.deepEqual([...out], [16384, 16384, 16384, 16384]);
	assert.equal(res.flush().length, 0);
});

test('reset starts a clean epoch', () => {
	const res = new StreamingResampler(48000);
	run(res, sine(48000, 1000, 0.9, 4800));
	res.reset();
	assert.equal(res.inputSamples, 0);
	const block = [sine(48000, 1000, 0.5, 128)];
	assert.deepEqual(res.process(block), new StreamingResampler(48000).process(block));
});

test('invalid rates are rejected', () => {
	assert.throws(() => new StreamingResampler(0), RangeError);
	assert.throws(() => new StreamingResampler(Number.NaN), RangeError);
});
