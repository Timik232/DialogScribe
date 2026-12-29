import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	RecordingClock,
	closeInterval,
	highlightText,
	normalizeSegment,
	prepareSave,
	type LiveHighlight,
	type TimedSegment
} from './live-highlights.ts';

test('recording clock excludes pauses and starts only when capture starts', () => {
	const clock = new RecordingClock();
	clock.start(1000);
	clock.pause(3500);
	assert.equal(clock.seconds(12000), 2.5);
	clock.start(13000);
	assert.equal(clock.seconds(14500), 4);
	clock.pause(14500);
	assert.equal(clock.seconds(25000), 4);
});

test('timing QA on pause: an interval spanning a pause closes at recorded time, not wall time', () => {
	const clock = new RecordingClock();
	clock.start(0);
	let highlights: LiveHighlight[] = [{ start: 2, end: null, label: '' }];
	clock.pause(3000);
	assert.equal(clock.seconds(13_000), 3, 'paused wall time is not recorded');
	clock.start(13_000);
	highlights = closeInterval(highlights, 0, clock.seconds(14_000));
	assert.deepEqual(highlights, [{ start: 2, end: 4, label: '' }], 'the close lands at 4s recorded, not 14s wall');
});

test('intervals need end > start; a close at or before the start turns the mark into a point', () => {
	assert.deepEqual(closeInterval([{ start: 2, end: null, label: 'a' }], 0, 7), [{ start: 2, end: 7, label: 'a' }]);
	assert.deepEqual(closeInterval([{ start: 2, end: null, label: 'a' }], 0, 2), [{ start: 2, end: null, label: 'a' }]);
	assert.deepEqual(closeInterval([{ start: 2, end: null, label: 'a' }], 0, 1), [{ start: 2, end: null, label: 'a' }]);
});

test('legacy ASR arrival time is not a capture range', () => {
	const segment = normalizeSegment(
		{ text: 'текст', speaker: 'user', timestamp: 1700000010, source: 1 },
		0
	);
	assert.deepEqual(segment, {
		text: 'текст', speaker: 'user', timestamp: 1700000010, source: 1
	});
	assert.deepEqual(prepareSave([segment], [], null, 6).segments, [segment]);
});

test('legacy capture ranges receive the session offset regardless of ASR delay', () => {
	const segment = normalizeSegment(
		{ text: 'текст', speaker: 'opponent', timestamp: 1700000010, start: 1, end: 2 },
		8
	);
	assert.equal(segment.start, 9);
	assert.equal(segment.end, 10);
});

test('marks match late transcripts at recorded time on both sides of a pause', () => {
	const clock = new RecordingClock();
	clock.start(0);
	const point: LiveHighlight = { start: clock.seconds(2000), end: null, label: '' };
	clock.pause(3000);
	clock.start(13000);
	const resumedOrigin = clock.seconds(13000);
	const interval = { start: clock.seconds(13500), end: clock.seconds(14000), label: '' };
	const utterances = [
		normalizeSegment({ text: 'untimed', speaker: 'user', timestamp: 1700000030 }, 0),
		normalizeSegment({ text: 'before', speaker: 'user', timestamp: 1700000031, start: 1, end: 2.5 }, 0),
		normalizeSegment({ text: 'after', speaker: 'opponent', timestamp: 1700000032, start: resumedOrigin, end: resumedOrigin + 1.5 }, 0)
	];
	assert.equal(highlightText(utterances, point), 'before');
	assert.equal(highlightText(utterances, interval), 'after');
	assert.equal(highlightText(utterances, { start: 13.5, end: null, label: '' }), '');
});

const mic = (start: number, text: string): TimedSegment => ({ text, speaker: 'user', timestamp: start, start, end: start + 1 });
const tab = (start: number, text: string): TimedSegment => ({ text, speaker: 'opponent', timestamp: start, start, end: start + 1 });

test('save orders interleaved audio sources by start and joins turn texts without raw labels', () => {
	const payload = prepareSave([mic(4, 'г'), tab(1, 'а'), mic(2, 'б'), tab(3, 'в')], [], null, 9);
	assert.deepEqual(payload.segments.map((s) => s.text), ['а', 'б', 'в', 'г']);
	assert.equal(payload.full_text, 'а б в г', 'space-joined texts only: the server rebuilds full_text from cleaned turns in this form');
	assert.equal(payload.duration, 9);
});

test('save keeps arrival order for equal starts and closes the active interval', () => {
	const payload = prepareSave([mic(2, 'б'), tab(2, 'а')], [{ start: 1, end: null, label: '' }], 0, 5);
	assert.deepEqual(payload.segments.map((s) => s.text), ['б', 'а']);
	assert.deepEqual(payload.highlights, [{ start: 1, end: 5, label: '' }]);
});

test('saved duration covers segment ends and all highlights', () => {
	assert.equal(prepareSave([{ start: 1, end: 9, text: 'x', speaker: 'user', timestamp: 1 }], [{ start: 4, end: 8, label: '' }], null, 3).duration, 9);
	assert.equal(prepareSave([], [{ start: 5, end: null, label: '' }], null, 3).duration, 5);
});
