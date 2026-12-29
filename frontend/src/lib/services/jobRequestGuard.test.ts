import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createJobRequestGuard } from './jobRequestGuard.ts';

test('a pending retry excludes a new submission until it settles', () => {
	const requests = createJobRequestGuard();
	const retry = requests.start();
	assert.ok(retry);
	assert.equal(requests.start(), null);
	assert.equal(retry.current(), true);
	retry.finish();
	assert.ok(requests.start());
});

test('unmount invalidates pending responses and rejects new operations', () => {
	const requests = createJobRequestGuard();
	const request = requests.start();
	assert.ok(request);
	requests.dispose();
	assert.equal(request.current(), false);
	request.finish();
	assert.equal(requests.start(), null);
});
