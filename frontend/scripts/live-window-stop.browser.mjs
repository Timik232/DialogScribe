// Run on a fresh /live-hints page with a local authenticated dev fixture.
export async function runLiveWindowStop(incomplete = false) {
	const originalSocket = window.WebSocket;
	const originalRecorder = window.MediaRecorder;
	const originalMic = navigator.mediaDevices.getUserMedia;
	const { promise: reading, resolve: readStarted } = Promise.withResolvers();
	const { promise: tail, resolve: releaseTail } = Promise.withResolvers();
	const { promise: stopSent, resolve: gotStop } = Promise.withResolvers();
	const frames = [];
	let socket;
	const header = document.querySelector('[data-testid="live-session"]');

	function assert(condition, message) {
		if (!condition) throw new Error(message);
	}

	async function until(find) {
		if (find()) return;
		await new Promise((resolve, reject) => {
			const observer = new MutationObserver(() => {
				if (find()) {
					clearTimeout(timer);
					observer.disconnect();
					resolve();
				}
			});
			const timer = setTimeout(() => {
				observer.disconnect();
				reject(new Error('Live page did not reach expected state'));
			}, 3000);
			observer.observe(document.body, { childList: true, subtree: true, attributes: true });
		});
	}

	window.WebSocket = class {
		static OPEN = 1;
		readyState = 1;
		constructor() {
			socket = this;
			queueMicrotask(() => this.onopen());
		}
		reply(data) { this.onmessage({ data: JSON.stringify(data) }); }
		send(frame) {
			const type = typeof frame === 'string' ? JSON.parse(frame).type : 'audio';
			frames.push(type);
			if (type === 'auth') queueMicrotask(() => this.reply({ type: 'auth_ok' }));
			if (type === 'session_config') queueMicrotask(() => this.reply({ type: 'status', status: 'ready' }));
			if (type === 'stop') gotStop();
		}
		close() { this.readyState = 3; }
	};
	window.MediaRecorder = class {
		static isTypeSupported() { return true; }
		start() { this.state = 'recording'; }
		stop() {
			this.state = 'inactive';
			queueMicrotask(() => {
				this.ondataavailable({ data: {
					size: 128,
					arrayBuffer() { readStarted(); return tail; }
				} });
				this.onstop();
			});
		}
	};
	navigator.mediaDevices.getUserMedia = async () => new MediaStream();

	try {
		header.click();
		await until(() => document.querySelector('.live-audio-capture .btn-start'));
		document.querySelector('.live-audio-capture .btn-start').click();
		await until(() => document.querySelector('.live-audio-capture .btn-stop'));
		header.click(); // Recorder has not produced a periodic chunk.
		await reading;
		assert(socket.readyState === 1 && !frames.includes('stop'), 'Closed or sent stop before the recorder tail');
		releaseTail(new ArrayBuffer(128));
		await stopSent;
		assert(frames.slice(-2).join(',') === 'audio,stop', 'Final audio must precede stop');
		assert(socket.readyState === 1 && header.disabled, 'Must wait for stop acknowledgement');

		socket.reply({ type: 'transcript', speaker: 'user', text: 'final words', timestamp: Date.now() / 1000 });
		socket.reply({ type: 'stopped', incomplete });
		await until(() => !document.querySelector('.live-audio-capture'));
		assert(document.body.textContent.includes('final words'), 'Final transcript was lost');
		assert(Boolean(document.querySelector('[data-testid="live-banner"]')) === incomplete, 'Wrong incomplete state');
		assert(socket.readyState === 3, 'Socket left open after acknowledgement');
	} finally {
		releaseTail(new ArrayBuffer(0));
		window.WebSocket = originalSocket;
		window.MediaRecorder = originalRecorder;
		navigator.mediaDevices.getUserMedia = originalMic;
	}
}
