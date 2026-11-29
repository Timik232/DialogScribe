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
	advertisesStream
} from './live-stream-protocol.ts';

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
