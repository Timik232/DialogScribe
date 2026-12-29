import { test } from 'node:test';
import assert from 'node:assert/strict';
import { MAX_ALIASES, MAX_TERMS, MAX_TERM_LENGTH, validateDictionary, type DictionaryTerm } from './dictionaryRules.ts';

test('a well-formed dictionary validates', () => {
	assert.equal(validateDictionary([{ term: 'GigaAM', aliases: ['гигаам', 'Giga AM'] }, { term: 'DialogScribe', aliases: [] }]), '');
});

test('term and alias length limits produce a Russian message naming the row', () => {
	assert.equal(validateDictionary([{ term: '   ', aliases: [] }]), 'Термин № 1: укажите от 1 до 100 символов.');
	assert.equal(validateDictionary([{ term: 'x'.repeat(MAX_TERM_LENGTH + 1), aliases: [] }]), 'Термин № 1: укажите от 1 до 100 символов.');
	assert.equal(validateDictionary([{ term: 'GigaAM', aliases: ['ok', ''] }]), 'Термин «GigaAM», вариант 2: укажите от 1 до 100 символов.');
});

test('duplicate terms are rejected case-insensitively after trimming', () => {
	assert.equal(
		validateDictionary([{ term: 'GigaAM', aliases: [] }, { term: '  gigaam ', aliases: [] }]),
		'Термин «gigaam» уже есть в словаре.'
	);
});

test('a repeated alias inside one term is rejected', () => {
	assert.equal(
		validateDictionary([{ term: 'GigaAM', aliases: ['гигаам', 'Гигаам'] }]),
		'Термин «GigaAM»: вариант «Гигаам» повторяется.'
	);
});

test('an alias equal to its own term is rejected', () => {
	assert.equal(validateDictionary([{ term: 'GigaAM', aliases: ['gigaam'] }]), 'Термин «GigaAM»: вариант совпадает с самим термином.');
});

test('an alias already bound to another term is rejected and names that term', () => {
	assert.equal(
		validateDictionary([{ term: 'GigaAM', aliases: ['модель'] }, { term: 'Vosk', aliases: ['Модель'] }]),
		'Вариант «Модель» уже указан для термина «GigaAM».'
	);
});

test('alias and term counts are capped', () => {
	const tooManyAliases: DictionaryTerm[] = [{ term: 'T', aliases: Array.from({ length: MAX_ALIASES + 1 }, (_, i) => `a${i}`) }];
	assert.equal(validateDictionary(tooManyAliases), 'Термин «T»: не более 10 вариантов.');
	const tooManyTerms: DictionaryTerm[] = Array.from({ length: MAX_TERMS + 1 }, (_, i) => ({ term: `t${i}`, aliases: [] }));
	assert.equal(validateDictionary(tooManyTerms), 'Можно добавить не более 300 терминов.');
});
