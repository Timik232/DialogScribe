import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
	normalizeSegments,
	turnAtMark,
	splitSegment,
	mergeSegments,
	replaceText,
	validateDraft,
	fullTextDiffers,
	prepareVersionRestore,
	transcriptPatch,
	transcriptSaveMode
} from './transcriptEditor.ts';
import type { Draft } from './transcriptEditor.ts';

test('marks on boundaries go to the following turn and late marks stay at the end', () => {
	const turns = [{ start: 0, end: 2, text: 'one' }, { start: 2, end: 5, text: 'two' }];
	assert.equal(turnAtMark(turns, 1), 0);
	assert.equal(turnAtMark(turns, 2), 1);
	assert.equal(turnAtMark(turns, 6), 1);
	assert.equal(turnAtMark([], 0), -1);
});

test('legacy timestamps become relative and text-only transcripts remain editable', () => {
	assert.deepEqual(normalizeSegments([{ text: 'one', timestamp: 100 }, { text: 'two', timestamp: 104 }], '', 8), [
		{ text: 'one', start: 0, end: 4 },
		{ text: 'two', start: 4, end: 8 }
	]);
	assert.deepEqual(normalizeSegments([], 'whole text', 9), [{ text: 'whole text', start: 0, end: 9 }]);
});

test('splitting at the cursor and merging back loses no text and keeps the time range', () => {
	const segment = { text: 'hello world', start: 2, end: 13, speaker: 'a' };
	const [head, tail] = splitSegment(segment, 5);
	assert.deepEqual([head, tail], [
		{ text: 'hello', start: 2, end: 7, speaker: 'a' },
		{ text: ' world', start: 7, end: 13, speaker: 'a' }
	]);
	assert.deepEqual(mergeSegments(head, tail), segment);
	const midWord = splitSegment({ text: 'привет', start: 0, end: 6 }, 3);
	const rejoined = mergeSegments(midWord[0], midWord[1]);
	assert.equal(rejoined.text, 'при вет');
	assert.equal(rejoined.end, 6);
});

test('merging adjacent turns inserts a space only at word boundaries and takes the latest end', () => {
	assert.equal(mergeSegments({ text: 'Привет', start: 0, end: 5 }, { text: 'как дела', start: 4, end: 7 }).text, 'Привет как дела');
	assert.equal(mergeSegments({ text: 'Привет', start: 0, end: 5 }, { text: ' как дела', start: 4, end: 7 }).text, 'Привет как дела');
	assert.equal(mergeSegments({ text: 'Привет ', start: 0, end: 5 }, { text: 'как дела', start: 4, end: 7 }).text, 'Привет как дела');
	const merged = mergeSegments({ text: 'a', start: 0, end: 5, speaker: 'A' }, { text: 'b', start: 4, end: 3 });
	assert.deepEqual(merged, { text: 'a b', start: 0, end: 5, speaker: 'A' });
});

test('validation mirrors the backend: empty text, unsorted starts, end beyond duration', () => {
	const ok = [
		{ text: 'a', start: 0, end: 4 },
		{ text: 'b', start: 3, end: 9.05 }
	];
	assert.deepEqual(validateDraft(ok, 9), []);
	assert.deepEqual(validateDraft([{ text: 'a', start: 0, end: 4 }, { text: '  ', start: 4, end: 6 }], 9), ['Реплика 2 пуста']);
	assert.deepEqual(validateDraft([{ text: 'b', start: 4, end: 6 }, { text: 'a', start: 0, end: 4 }], 9), ['Начала реплик должны идти по возрастанию (реплика 2)']);
	assert.deepEqual(validateDraft([{ text: 'a', start: 0, end: 9.06 }], 9), ['Конец реплики 1 позже конца записи']);
	assert.deepEqual(validateDraft([{ text: 'a', start: -1, end: 4 }], 9), ['Начало реплики 1 раньше нуля']);
	assert.deepEqual(validateDraft([{ text: 'a', start: 5, end: 4 }], 9), ['Конец реплики 1 раньше начала']);
	assert.deepEqual(validateDraft([], 9), ['Добавьте хотя бы одну реплику']);
});

test('old full_text that disagrees with old segments is detected, whitespace differences are not', () => {
	const segments = [{ text: 'a', start: 0, end: 1 }, { text: 'b', start: 1, end: 2 }];
	assert.equal(fullTextDiffers('a  b\n', segments), false);
	assert.equal(fullTextDiffers('a c', segments), true);
});

const savedLegacyDraft: Draft = {
	title: 'Original title',
	segments: normalizeSegments([{ text: 'Stale turn', timestamp: 100, speaker: 'A' }], 'Corrected text', 6),
	speaker_names: {},
	highlights: []
};

test('renaming a mismatched legacy transcript sends only the title', () => {
	assert.deepEqual(transcriptPatch({ ...savedLegacyDraft, title: 'New title' }, savedLegacyDraft), {
		title: 'New title'
	});
});

test('changing speaker names and highlights does not send legacy turns', () => {
	const speaker_names = { A: 'Alice' };
	const highlights = [{ start: 2, end: null, label: 'Mark' }];
	assert.deepEqual(transcriptPatch({ ...savedLegacyDraft, speaker_names, highlights }, savedLegacyDraft), {
		speaker_names, highlights
	});
});

test('explicitly keeping legacy turns sends them even when their values have not changed', () => {
	assert.deepEqual(transcriptPatch({ ...savedLegacyDraft, replaceTranscript: true }, savedLegacyDraft), {
		segments: [{ text: 'Stale turn', start: 0, end: 6, speaker: 'A' }]
	});
});

test('choosing the saved full text sends it as one turn', () => {
	const segments = [{ text: 'Corrected text', start: 0, end: 6 }];
	assert.deepEqual(transcriptPatch({ ...savedLegacyDraft, segments, replaceTranscript: true }, savedLegacyDraft), {
		segments
	});
});

test('ordinary edits to a turn send the changed turns without touching metadata', () => {
	const saved = { ...savedLegacyDraft, segments: [{ text: 'Corrected text', start: 0, end: 6 }] };
	const segments = [{ ...saved.segments[0], end: 5 }];
	assert.deepEqual(transcriptPatch({ ...saved, segments }, saved), { segments });
});

test('an unresolved legacy text choice permits metadata saves but blocks changed turns', () => {
	const state = { busy: false, pendingRestore: false, mismatch: true, conflict: false };
	const rename = { title: 'New title' };
	const edit = { segments: [{ text: 'Edited turn', start: 0, end: 6 }] };

	assert.equal(transcriptSaveMode(rename, state), 'save');
	assert.equal(transcriptSaveMode(edit, state), null);
	assert.equal(transcriptSaveMode(edit, { ...state, mismatch: false }), 'save');
	assert.equal(transcriptSaveMode(edit, { ...state, conflict: true }), null);
});

test('a revision conflict requires the explicit overwrite path, unless a restore choice is pending', () => {
	const state = { busy: false, pendingRestore: false, mismatch: true, conflict: true };
	const rename = { title: 'New title' };

	assert.equal(transcriptSaveMode(rename, state), 'overwrite');
	assert.equal(transcriptSaveMode(rename, { ...state, pendingRestore: true }), null);
	assert.equal(transcriptSaveMode(rename, { ...state, busy: true }), null);
	assert.equal(transcriptSaveMode({}, state), null);
});

test('a matching version restores its title, turns, speakers and highlights without asking for a text choice', () => {
	const turns = [{ text: 'one', start: 0, end: 3, speaker: 'A' }, { text: 'two', start: 3, end: 6 }];
	const speaker_names = { A: 'Alice' };
	const highlights = [{ start: 2, end: null, label: 'Mark' }];
	assert.deepEqual(prepareVersionRestore({
		title: 'Saved title',
		full_text: 'one\ntwo',
		segments_json: turns,
		speaker_names,
		highlights
	}, { title: 'Draft title', duration: 6 }), {
		turns: { title: 'Saved title', segments: turns, speaker_names, highlights, replaceTranscript: true },
		fullText: null
	});
});

test('a mismatching version offers its exact full text and its timed turns as separate restores', () => {
	const turns = [{ text: 'Old turns', start: 1, end: 4, speaker: 'A' }];
	const speaker_names = { A: 'Alice' };
	const highlights = [{ start: 2, end: null, label: 'Mark' }];
	const restored = prepareVersionRestore({
		title: 'Saved title',
		full_text: 'Legacy-edited\nversion text',
		segments_json: turns,
		speaker_names,
		highlights
	}, { title: 'Draft title', duration: 6 });
	assert.deepEqual(restored, {
		turns: { title: 'Saved title', segments: turns, speaker_names, highlights, replaceTranscript: true },
		fullText: {
			title: 'Saved title',
			segments: [{ text: 'Legacy-edited\nversion text', start: 0, end: 6 }],
			speaker_names,
			highlights,
			replaceTranscript: true
		}
	});
});

test('a legacy original without a title leaves the draft title intact', () => {
	assert.deepEqual(prepareVersionRestore({
		full_text: 'Original text',
		segments_json: null
	}, { title: 'Draft title', duration: 6 }), {
		turns: {
			title: 'Draft title',
			segments: [{ text: 'Original text', start: 0, end: 6 }],
			speaker_names: {},
			highlights: [],
			replaceTranscript: true
		},
		fullText: null
	});
});

test('restoring a version can replace the full text even if its timed turns already match the draft', () => {
	const { turns } = prepareVersionRestore({
		full_text: 'Stale turn',
		segments_json: savedLegacyDraft.segments
	}, { title: savedLegacyDraft.title, duration: 6 });

	assert.deepEqual(transcriptPatch(turns, savedLegacyDraft), { segments: savedLegacyDraft.segments });
});

test('replacement treats search as literal text', () => {
	assert.equal(replaceText('a.b aXb a.b', 'a.b', '$&'), '$& aXb $&');
	assert.equal(replaceText('abc', '', 'x'), 'abc');
});
