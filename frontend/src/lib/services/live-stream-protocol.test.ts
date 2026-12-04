import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	applyPreview,
	applyTranscript,
	decodePcmHeader,
	discardPreviews,
	encodePcmPacket,
	initialStreamState,
	PcmSequencer,
	previewText,
	readStreamAck,
	advertisesStream,
	splitPcmPackets
} from './live-stream-protocol.ts';
import { StreamingResampler } from '../audio/resampler.ts';

test('packet layout: tag, u32 LE seq, PCM16LE samples', () => {
	const bytes = encodePcmPacket(2, 0x01020304, new Int16Array([-1, 32767, -32768]));
	assert.deepEqual([...bytes], [2, 4, 3, 2, 1, 0xff, 0xff, 0xff, 0x7f, 0x00, 0x80]);
	assert.equal(bytes.length, 11);
	assert.deepEqual(decodePcmHeader(bytes), { source: 2, seq: 0x01020304, samples: 3 });
	const mic = encodePcmPacket(1, 0, new Int16Array(1600));
	assert.equal(mic.length, 3205);
	assert.equal(mic[0], 1);
	assert.deepEqual(decodePcmHeader(mic), { source: 1, seq: 0, samples: 1600 });
});

test('packet validation rejects contract violations', () => {
	assert.throws(() => encodePcmPacket(3 as 1, 0, new Int16Array(1)), RangeError);
	assert.throws(() => encodePcmPacket(1, -1, new Int16Array(1)), RangeError);
	assert.throws(() => encodePcmPacket(1, 1.5, new Int16Array(1)), RangeError);
	assert.throws(() => encodePcmPacket(1, 2 ** 32, new Int16Array(1)), RangeError);
	assert.throws(() => encodePcmPacket(1, 0, new Int16Array(0)), RangeError);
	assert.throws(() => encodePcmPacket(1, 0, new Int16Array(1601)), RangeError);
	assert.doesNotThrow(() => encodePcmPacket(1, 0xffffffff, new Int16Array(1)));
});

test('sequencer counts per source from 0 and restarts on epoch reset', () => {
	const seq = new PcmSequencer();
	assert.deepEqual([seq.nextSeq(1), seq.nextSeq(2), seq.nextSeq(1), seq.nextSeq(1), seq.nextSeq(2)], [0, 0, 1, 2, 1]);
	seq.reset();
	assert.deepEqual([seq.nextSeq(1), seq.nextSeq(2)], [0, 0]);
});

test('preview words accumulate per source and never become segments', () => {
	let s = initialStreamState();
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, words: [{ n: 0, text: 'при', start: 0, end: 0.2 }] });
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, words: [{ n: 1, text: 'вет', start: 0.2, end: 0.4 }] });
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, words: [{ n: 0, text: 'мир', start: 0, end: 0.3 }] });
	assert.equal(previewText(s)[1], 'при вет');
	assert.equal(previewText(s)[2], 'мир');
	assert.equal(s.segments.length, 0);
});

test('transcript trims only the covered source', () => {
	let s = initialStreamState();
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, words: [{ n: 0, text: 'a', start: 0, end: 0.1 }, { n: 1, text: 'b', start: 0.1, end: 0.2 }, { n: 2, text: 'c', start: 0.2, end: 0.3 }] });
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, words: [{ n: 0, text: 'x', start: 0, end: 0.1 }] });
	s = applyTranscript(s, { text: 'a b', speaker: 'user', timestamp: 1, source: 1, covered_word_n: 1 });
	assert.equal(previewText(s)[1], 'c');
	assert.equal(previewText(s)[2], 'x');
	assert.equal(s.segments.length, 1);
	s = applyTranscript(s, { text: 'c', speaker: 'user', timestamp: 2, source: 1, covered_word_n: 2 });
	assert.equal(previewText(s)[1], '');
	assert.equal(s.previews[1], null);
	assert.equal(previewText(s)[2], 'x');
});

test('late, stale and malformed preview words are ignored', () => {
	let s = initialStreamState();
	s = applyTranscript(s, { text: 'a', speaker: 'user', timestamp: 1, source: 1, covered_word_n: 4 });
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 1, words: [{ n: 3, text: 'old', start: 0, end: 0 }, { n: 5, text: 'new', start: 0, end: 0 }] });
	assert.equal(previewText(s)[1], 'new');
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 1, words: [{ n: 2, text: 'stale', start: 0, end: 0 }] });
	assert.equal(previewText(s)[1], 'new');
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 1, words: [{ n: 'x' as unknown as number, text: 'bad', start: 0, end: 0 }, { n: 6, text: '', start: 0, end: 0 }] });
	assert.equal(previewText(s)[1], 'new');
	s = applyPreview(s, { type: 'preview', source: 3 as 1, epoch: 1, words: [{ n: 9, text: 'nope', start: 0, end: 0 }] });
	assert.equal(previewText(s)[1], 'new');
	assert.equal(s.previews[2], null);
});

test('transcript without v2 fields keeps legacy behaviour', () => {
	let s = initialStreamState();
	s = applyTranscript(s, { text: 'привет', speaker: 'opponent', timestamp: 5 });
	assert.deepEqual(s.segments, [{ text: 'привет', speaker: 'opponent', timestamp: 5 }]);
	assert.deepEqual(s.covered, { 1: -1, 2: -1 });
});

test('discardPreviews keeps committed text and drops drafts', () => {
	let s = initialStreamState();
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, words: [{ n: 0, text: 'draft', start: 0, end: 0 }] });
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, words: [{ n: 0, text: 'tab', start: 0, end: 0 }] });
	s = applyTranscript(s, { text: 'done', speaker: 'user', timestamp: 1, source: 1, covered_word_n: 0 });
	s = discardPreviews(s);
	assert.deepEqual(previewText(s), { 1: '', 2: '' });
	assert.equal(s.segments[0].text, 'done');
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, words: [{ n: 5, text: 'again', start: 0, end: 0 }] });
	s = discardPreviews(s, 1);
	assert.equal(previewText(s)[1], '');
});

test('splitPcmPackets: full packets first, remainder last, order preserved', () => {
	const sizes = (samples: Int16Array, packetSamples = 1600) => splitPcmPackets(samples, packetSamples).map((p) => p.length);
	const ramp = (n: number) => Int16Array.from({ length: n }, (_, i) => (i % 30000) - 15000);
	assert.deepEqual(sizes(ramp(1611)), [1600, 11]);
	assert.deepEqual(sizes(ramp(1600)), [1600]);
	assert.deepEqual(sizes(ramp(3200)), [1600, 1600]);
	assert.deepEqual(sizes(ramp(0)), []);
	assert.deepEqual(sizes(ramp(1)), [1]);
	assert.deepEqual(sizes(ramp(3199)), [1600, 1599]);
	assert.deepEqual(sizes(ramp(5), 2), [2, 2, 1]);
	assert.deepEqual(sizes(ramp(5), 0), [1, 1, 1, 1, 1], 'degenerate size is clamped to 1');
	assert.deepEqual(sizes(ramp(5000), 9999), [1600, 1600, 1600, 200], 'a larger request is clamped to the wire limit');
	// Total sample count and order are preserved end to end.
	const source = ramp(4811);
	const chunks = splitPcmPackets(source, 1600);
	assert.equal(chunks.reduce((a, c) => a + c.length, 0), source.length);
	assert.deepEqual(chunks.flatMap((c) => [...c]), [...source]);
});

test('44.1 kHz flush: pending + resampler tail above 1600 is split into wire-sized packets', () => {
	// Same framing as the worklet: emit 1600 while streaming, flush() at the end.
	let found = 0;
	for (let n = 42000; n < 46200 && found < 5; n += 1) {
		const res = new StreamingResampler(44100);
		let pending = new Int16Array(0) as Int16Array<ArrayBufferLike>;
		const emit = (pcm: Int16Array<ArrayBufferLike>) => {
			pending = pending.length ? Int16Array.from([...pending, ...pcm]) : pcm;
		};
		const packets: Int16Array<ArrayBufferLike>[] = [];
		let fed = 0;
		while (fed < n) {
			const size = Math.min(128, n - fed);
			emit(res.process([new Float32Array(size).map((_, i) => Math.sin((fed + i) / 20))]));
			while (pending.length >= 1600) {
				packets.push(pending.slice(0, 1600));
				pending = pending.slice(1600);
			}
			fed += size;
		}
		const tail = res.flush();
		const oversized = pending.length + tail.length;
		if (oversized <= 1600) continue;
		found++;
		if (pending.length) emit(tail);
		const flushed = pending.length ? splitPcmPackets(pending, 1600) : [];
		assert.ok(flushed.length >= 2, 'oversize flush is split');
		assert.ok(flushed.every((p) => p.length >= 1 && p.length <= 1600));
		const total = [...packets, ...flushed].reduce((a, p) => a + p.length, 0);
		assert.equal(total, Math.ceil((n * 160) / 441), 'no sample lost or duplicated');
	}
	assert.equal(found, 5, 'the oversized case exists at 44.1 kHz');
});

test('negotiation helpers read the v2 ack strictly', () => {
	assert.deepEqual(readStreamAck({ status: 'ready', protocol: 2, audio_protocol: 'pcm_stream_v2', packet_ms: 100, max_packet_samples: 1600 }), { packetMs: 100, maxPacketSamples: 1600 });
	assert.equal(readStreamAck({ status: 'ready', protocol: 2, audio_protocol: 'pcm_stream_v2', packet_ms: 100, max_packet_samples: 5000 })?.maxPacketSamples, 1600);
	assert.equal(readStreamAck({ status: 'ready' }), null);
	assert.equal(readStreamAck({ status: 'ready', protocol: 1, audio_protocol: 'pcm_stream_v2', packet_ms: 100, max_packet_samples: 1600 }), null);
	assert.equal(readStreamAck({ protocol: 2, audio_protocol: 'pcm_stream_v2', packet_ms: 0, max_packet_samples: 1600 }), null);
	assert.equal(advertisesStream({ audio_protocols: ['pcm_stream_v2'] }), true);
	assert.equal(advertisesStream({ audio_protocols: [] }), false);
	assert.equal(advertisesStream({ status: 'ready' }), false);
});

test('replace previews re-read the draft instead of appending', () => {
	let s = initialStreamState();
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, replace: true, words: [{ n: 0, text: 'при', start: 0, end: 1 }] });
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, replace: true, words: [{ n: 1, text: 'привет', start: 0, end: 2 }] });
	assert.equal(previewText(s)[1], 'привет');
	assert.deepEqual(
		s.previews[1]?.words.map((w) => w.n),
		[1]
	);
	// an empty replace withdraws the draft; without a draft it is a no-op
	assert.equal(applyPreview(s, { type: 'preview', source: 2, epoch: 0, replace: true, words: [] }), s);
	s = applyPreview(s, { type: 'preview', source: 1, epoch: 0, replace: true, words: [] });
	assert.equal(s.previews[1], null);
	// the committed floor still applies, and numbers keep growing after a commit
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, replace: true, words: [{ n: 0, text: 'x', start: 0, end: 1 }] });
	s = applyTranscript(s, { text: 'x', speaker: 'user', timestamp: 0, source: 2, covered_word_n: 0 });
	assert.equal(s.previews[2], null);
	assert.equal(applyPreview(s, { type: 'preview', source: 2, epoch: 0, replace: true, words: [{ n: 0, text: 'x', start: 0, end: 1 }] }), s);
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, replace: true, words: [{ n: 1, text: 'y', start: 1, end: 2 }] });
	assert.equal(previewText(s)[2], 'y');
	// a mixed (non-replace) preview still appends to what the replace preview left
	s = applyPreview(s, { type: 'preview', source: 2, epoch: 0, words: [{ n: 2, text: 'z', start: 2, end: 3 }] });
	assert.equal(previewText(s)[2], 'y z');
});
