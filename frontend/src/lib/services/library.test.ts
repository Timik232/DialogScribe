import { test } from 'node:test';
import assert from 'node:assert/strict';
import { addTag, chatHistory, listParams, localDayInstant } from './library.ts';

test('calendar bounds use local midnight and the following local day across DST', () => {
	const previous = process.env.TZ;
	process.env.TZ = 'America/New_York';
	try {
		assert.equal(localDayInstant('2026-03-08'), '2026-03-08T05:00:00.000Z');
		assert.equal(localDayInstant('2026-03-08', true), '2026-03-09T04:00:00.000Z');
		assert.ok(localDayInstant('0099-12-31').startsWith('0099-12-31'));
	} finally {
		if (previous === undefined) delete process.env.TZ;
		else process.env.TZ = previous;
	}
});

test('filter selection cannot exceed the API limit', () => {
	assert.throws(() => listParams({ q: '', tags: Array.from({ length: 21 }, (_, i) => String(i)), from: '', to: '' }, 50, 0));
});

test('list serializes every selected tag and date boundaries', () => {
	const params = listParams({ q: ' test ', tags: ['one', 'two'], from: '2026-01-01', to: '2026-01-02' }, 50, 100);
	assert.deepEqual(params.getAll('tag'), ['one', 'two']);
	assert.equal(params.get('q'), 'test');
	assert.equal(params.get('offset'), '100');
	assert.equal(params.get('date_to'), localDayInstant('2026-01-02', true));
});

test('tag validation trims and enforces count and length', () => {
	assert.deepEqual(addTag([], '  hello  ').tags, ['hello']);
	assert.ok(addTag([], 'x'.repeat(41)).error);
	assert.ok(addTag(Array.from({ length: 20 }, (_, i) => String(i)), 'new').error);
	assert.ok(addTag(['hello'], ' hello ').error);
	assert.ok(addTag(['Релиз'], ' РЕЛИЗ ').error);
});

test('chat history keeps only the last eight bounded messages', () => {
	const messages = Array.from({ length: 10 }, (_, i) => ({ role: 'user' as const, content: String(i).repeat(5000) }));
	const history = chatHistory(messages);
	assert.equal(history.length, 8);
	assert.equal(history[0].content, '2'.repeat(4000));
});
