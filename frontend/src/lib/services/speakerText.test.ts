import { test } from 'node:test';
import assert from 'node:assert/strict';
import { speakerPrefixedText } from './speakerText.ts';

const segment = (text: string, start: number, speaker?: string) => ({ text, start, end: start + 1, speaker });

test('a result without speakers keeps its full text untouched', () => {
	const fullText = 'Обычный текст без диаризации.';
	assert.equal(speakerPrefixedText([segment(fullText, 0)], fullText, { A: 'Анна' }), fullText);
});

test('diarized segments become one speaker-prefixed line each, mapped through the names', () => {
	const text = speakerPrefixedText(
		[segment('Привет.', 0, 'SPEAKER_01'), segment('Здравствуйте.', 1, 'SPEAKER_02')],
		'Привет. Здравствуйте.',
		{ SPEAKER_01: 'Анна', SPEAKER_02: 'Борис' }
	);
	assert.equal(text, 'Анна: Привет.\nБорис: Здравствуйте.');
});

test('an unmapped speaker keeps its raw id and speaker-less segments stay plain', () => {
	const text = speakerPrefixedText(
		[segment('Реплика.', 0, 'SPEAKER_01'), segment('Без спикера.', 1)],
		'Реплика. Без спикера.',
		{}
	);
	assert.equal(text, 'SPEAKER_01: Реплика.\nБез спикера.');
});

test('speaker names never rewrite words inside the transcript text', () => {
	const text = speakerPrefixedText(
		[segment('Слово анна встречается в тексте.', 0, 'SPEAKER_01')],
		'Слово анна встречается в тексте.',
		{ SPEAKER_01: 'Анна' }
	);
	assert.equal(text, 'Анна: Слово анна встречается в тексте.');
});
