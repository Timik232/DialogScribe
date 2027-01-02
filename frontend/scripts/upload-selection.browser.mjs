// Run in a browser against a local, authenticated dev fixture for either upload page.
// Each case should start with a fresh page and no existing jobs.
export const uploadSelectionCases = {
	transcribe: ['clear', 'invalid-input', 'invalid-zone-drop', 'page-drop-clear', 'invalid-page-drop', 'replace-in-flight'],
	autoflow: ['clear', 'invalid-input', 'invalid-zone-drop', 'clear-in-flight', 'replace-in-flight']
};

function assert(condition, message) {
	if (!condition) throw new Error(message);
}

function element(selector) {
	const node = document.querySelector(selector);
	assert(node, `Missing ${selector}`);
	return node;
}

function transfer(file) {
	const data = new DataTransfer();
	data.items.add(file);
	return data;
}

function pick(file) {
	const input = element('.uploader input[type=file]');
	input.files = transfer(file).files;
	input.dispatchEvent(new Event('change', { bubbles: true }));
}

function drop(file, selector) {
	const target = element(selector);
	const dataTransfer = transfer(file);
	target.dispatchEvent(new DragEvent('dragenter', { bubbles: true, cancelable: true, dataTransfer }));
	target.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer }));
}

function waitUntilEnabled(button) {
	if (!button.disabled) return Promise.resolve();
	return new Promise((resolve, reject) => {
		const observer = new MutationObserver(() => {
			if (button.disabled) return;
			observer.disconnect();
			clearTimeout(timeout);
			resolve();
		});
		const timeout = setTimeout(() => {
			observer.disconnect();
			reject(new Error('Submit did not enable after selecting a valid file'));
		}, 3000);
		observer.observe(button, { attributes: true, attributeFilter: ['disabled'] });
	});
}

export async function runUploadSelectionCase(route, scenario) {
	const originalFetch = window.fetch;
	const OriginalWebSocket = window.WebSocket;
	const requests = [];
	const sockets = [];
	const { promise: connected, resolve: connect } = Promise.withResolvers();
	const { promise: jobResponse, resolve: finishJob } = Promise.withResolvers();
	const frames = [];
	window.fetch = (input, init) => {
		if (input === '/api/jobs' && init?.method === 'POST') {
			requests.push(init.body.get('file'));
			return jobResponse;
		}
		return originalFetch(input, init);
	};
	window.WebSocket = class {
		constructor(url) {
			assert(new URL(url).pathname === '/api/autoflow/ws', `Unexpected WebSocket: ${url}`);
			sockets.push(this);
			connect(this);
		}
		send(frame) { frames.push(frame); }
		close() {}
	};

	try {
		const submit = element(`.${route}-btn`);
		const initial = new File(['original audio bytes'], 'original.wav', { type: 'audio/wav' });
		const invalid = new File(['not a supported extension'], 'invalid.txt', { type: 'audio/wav' });
		const replacement = new File(['different content'], 'replacement.mp3', { type: 'audio/mpeg' });
		const clear = () => element('.uploader .clear-btn').click();
		const filename = () => document.querySelector('.uploader .file-name')?.textContent;
		const pageTarget = '.page h1';

		if (scenario === 'page-drop-clear') drop(initial, pageTarget);
		else pick(initial);
		await waitUntilEnabled(submit);
		assert(filename() === initial.name, 'The selected file is not displayed in the uploader');

		if (scenario.endsWith('-in-flight')) {
			submit.click();
			if (scenario === 'clear-in-flight') clear();
			else pick(replacement);
			if (route === 'autoflow') {
				const socket = await connected;
				socket.onopen();
				socket.onmessage({ data: JSON.stringify({ type: 'auth_ok' }) });
				const meta = JSON.parse(frames[1]);
				assert(meta.filename === initial.name, `Upload metadata used ${meta.filename}, not the original filename`);
				assert(meta.bytes === initial.size, 'Upload metadata used the wrong byte count');
				assert(new TextDecoder().decode(frames[2]) === await initial.text(), 'WebSocket sent the wrong bytes');
			} else {
				assert(requests.length === 1, 'Expected one transcription upload');
				assert(requests[0].name === initial.name, 'Transcription submitted the wrong filename');
				assert(await requests[0].text() === await initial.text(), 'Transcription submitted the wrong bytes');
			}
			return;
		}

		switch (scenario) {
			case 'clear':
			case 'page-drop-clear': clear(); break;
			case 'invalid-input': pick(invalid); break;
			case 'invalid-zone-drop': drop(invalid, '.uploader .drop-zone'); break;
			case 'invalid-page-drop': drop(invalid, pageTarget); break;
			default: throw new Error(`Unknown scenario: ${scenario}`);
		}
		await Promise.resolve();
		submit.click();
		assert(submit.disabled && !filename(), 'The cleared or invalidated file is still selected');
		assert(requests.length + sockets.length === 0, 'Submitting after removal made an upload request');
		if (scenario.startsWith('invalid-')) {
			assert(document.querySelector('.uploader .error-banner'), 'The invalid replacement was not reported');
		}
	} finally {
		finishJob(Response.json({ id: 'selection-test', status: 'failed' }));
		window.fetch = originalFetch;
		window.WebSocket = OriginalWebSocket;
	}
}
