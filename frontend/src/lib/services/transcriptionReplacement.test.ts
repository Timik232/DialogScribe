import { afterEach, test } from 'node:test';
import assert from 'node:assert/strict';
import { markReplaceable, ownsReplacement } from './transcriptionReplacement.ts';

const key = 'dialogscribe_transcription';
const values = new Map<string, string>();
Object.defineProperty(globalThis, 'localStorage', {
	configurable: true,
	value: {
		getItem: (name: string) => values.get(name) ?? null,
		setItem: (name: string, value: string) => values.set(name, value)
	}
});
afterEach(() => values.clear());

test('replacement marker survives reload without duplicating transcription text', () => {
	const data = { text: 'old transcript', segments: [], duration: 1, language: 'ru' };
	values.set(key, JSON.stringify({ version: 2, data }));
	markReplaceable('job-token', values.get(key) ?? null);
	const stored = values.get(key);
	assert.ok(stored);
	assert.deepEqual(JSON.parse(stored), { version: 2, data, replacementToken: 'job-token' });
	assert.equal(ownsReplacement('job-token'), true);
});

test('a later selected result cannot be replaced by an earlier job', () => {
	values.set(key, JSON.stringify({ version: 2, data: { text: 'old' } }));
	markReplaceable('job-token', values.get(key) ?? null);
	values.set(key, JSON.stringify({ version: 2, data: { text: 'selected later' } }));
	assert.equal(ownsReplacement('job-token'), false);
});

test('marking does not claim a result changed since submission began', () => {
	const old = JSON.stringify({ version: 2, data: { text: 'old' } });
	values.set(key, JSON.stringify({ version: 2, data: { text: 'new selection' } }));
	assert.equal(markReplaceable('job-token', old), false);
	assert.equal(ownsReplacement('job-token'), false);
});
