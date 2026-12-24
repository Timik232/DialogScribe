import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	availableSummaryLayouts,
	formatSummaryInput,
	formatTimestamp,
	resolveSummaryLayout,
	summarySourceFingerprint,
	type SummaryLayout
} from './summaryLayout.ts';
import type { TranscriptionResult } from '../stores/transcription.ts';

function result(partial: Partial<TranscriptionResult>): TranscriptionResult {
	return {
		text: '',
		segments: [],
		duration: 0,
		language: 'ru',
		...partial
	};
}

test('plain synthetic whole-file segment offers only plain text', () => {
	const plain = result({
		text: 'Hello world',
		segments: [{ text: 'Hello world', start: 0, end: 42 }],
		duration: 42
	});
	assert.deepEqual(availableSummaryLayouts(plain), ['plain']);
	assert.equal(formatSummaryInput(plain, 'timestamps'), 'Hello world');
	assert.equal(formatSummaryInput(plain, 'diarization'), 'Hello world');
	assert.equal(resolveSummaryLayout(plain, 'timestamps'), 'plain');
});

test('explicit synthetic_whole_file overrides segment shape', () => {
	const twoSegments = result({
		text: 'First Second',
		segments: [
			{ text: 'First', start: 0, end: 5 },
			{ text: 'Second', start: 6, end: 12 }
		],
		duration: 12,
		synthetic_whole_file: true
	});
	assert.deepEqual(availableSummaryLayouts(twoSegments), ['plain']);

	const flaggedReal = result({
		text: 'Hello world',
		segments: [{ text: 'Hello world', start: 0, end: 42 }],
		duration: 42,
		synthetic_whole_file: false
	});
	assert.deepEqual(availableSummaryLayouts(flaggedReal), ['plain', 'timestamps']);
});

test('timestamp-only segments format in order with project time shape', () => {
	const timed = result({
		text: 'First Second',
		segments: [
			{ text: 'First', start: 0, end: 5 },
			{ text: 'Second', start: 6, end: 12 }
		],
		duration: 12
	});
	assert.deepEqual(availableSummaryLayouts(timed), ['plain', 'timestamps']);
	assert.equal(
		formatSummaryInput(timed, 'timestamps'),
		'[0:00 – 0:05] First\n[0:06 – 0:12] Second'
	);
	assert.equal(formatSummaryInput(timed, 'plain'), 'First Second');
	assert.equal(resolveSummaryLayout(timed, 'timestamps'), 'timestamps');
	assert.equal(formatTimestamp(3661), '1:01:01');
});

test('diarized segments map custom speaker names, keep unlabeled visible, speaker-only', () => {
	const diarized = result({
		text: 'Hello there, hi back, noise',
		segments: [
			{ text: 'Hello', start: 0, end: 2, speaker: 'Спикер №1' },
			{ text: 'there', start: 3, end: 4, speaker: 'Спикер №2' },
			{ text: 'hi back', start: 5, end: 6, speaker: 'Спикер №1' },
			{ text: 'noise', start: 7, end: 8 }
		],
		duration: 8,
		speaker_names: { 'Спикер №1': 'Иван' }
	});
	assert.deepEqual(availableSummaryLayouts(diarized), ['plain', 'timestamps', 'diarization']);
	const out = formatSummaryInput(diarized, 'diarization');
	assert.equal(out, 'Иван: Hello\nСпикер №2: there\nИван: hi back\nnoise');
	assert.equal(out.includes('['), false);
	assert.equal(resolveSummaryLayout(diarized, 'diarization'), 'diarization');
});

test('selection respected: each layout produces its own input text', () => {
	const timed = result({
		text: 'First Second',
		segments: [
			{ text: 'First', start: 0, end: 5 },
			{ text: 'Second', start: 6, end: 12 }
		],
		duration: 12
	});
	assert.notEqual(formatSummaryInput(timed, 'plain'), formatSummaryInput(timed, 'timestamps'));
	assert.equal(formatSummaryInput(timed, 'diarization'), 'First Second');
	assert.equal(formatSummaryInput(timed, 'bogus' as SummaryLayout), 'First Second');
});

test('summary recovery distinguishes exact bounds that display as the same timecodes', () => {
	const first = result({
		text: 'One phrase',
		segments: [{ text: 'One phrase', start: 0.1, end: 1.1 }],
		duration: 2,
	});
	const second = {
		...first,
		segments: [{ text: 'One phrase', start: 0.9, end: 1.9 }],
	};
	assert.equal(formatSummaryInput(first, 'timestamps'), formatSummaryInput(second, 'timestamps'));
	assert.notEqual(summarySourceFingerprint(first, 'timestamps'), summarySourceFingerprint(second, 'timestamps'));
	assert.equal(summarySourceFingerprint(first, 'timestamps'), summarySourceFingerprint(structuredClone(first), 'timestamps'));
	assert.equal(summarySourceFingerprint(first, 'plain'), summarySourceFingerprint(second, 'plain'));
});

test('malformed and legacy data fall back conservatively', () => {
	assert.deepEqual(availableSummaryLayouts(null), ['plain']);
	assert.deepEqual(availableSummaryLayouts(result({ text: 'No segments' })), ['plain']);
	assert.equal(formatSummaryInput(result({ text: 'No segments' }), 'timestamps'), 'No segments');

	const malformed = result({
		text: 'Broken clock',
		segments: [{ text: 'Broken clock', start: Number.NaN, end: 5 }],
		duration: 5
	});
	assert.deepEqual(availableSummaryLayouts(malformed), ['plain']);
	assert.equal(formatSummaryInput(malformed, 'timestamps'), 'Broken clock');

	// Legacy single real segment: ends before the recording, so timing is genuine.
	const legacySingle = result({
		text: 'Only utterance',
		segments: [{ text: 'Only utterance', start: 2, end: 10 }],
		duration: 20
	});
	assert.deepEqual(availableSummaryLayouts(legacySingle), ['plain', 'timestamps']);
	assert.equal(formatSummaryInput(legacySingle, 'timestamps'), '[0:02 – 0:10] Only utterance');

	// Empty-text segments do not invent lines.
	const emptyTexts = result({
		text: 'Kept',
		segments: [
			{ text: '', start: 0, end: 1 },
			{ text: 'Kept', start: 2, end: 3 }
		],
		duration: 3
	});
	assert.equal(formatSummaryInput(emptyTexts, 'timestamps'), '[0:02 – 0:03] Kept');
});
