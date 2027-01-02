<script lang="ts">
	import MicSelector from './MicSelector.svelte';
	import { LiveDrainError, PcmCaptureError, PcmStreamCapture } from '$lib/workers/pcmWorklet';
	import type { LiveSourceName } from '$lib/services/live-stream-protocol';

	let {
		mode = 'legacy',
		maxPacketSamples = 1600,
		paused = false,
		stopping = false,
		elapsedSeconds = 0,
		onstart,
		onstop,
		onrecordingchange,
		onchunk,
		legacyOrigin,
		onpacket
	}: {
		/** 'legacy' = v1 MediaRecorder; 'stream' = v2 AudioWorklet. */
		mode?: 'legacy' | 'stream';
		maxPacketSamples?: number;
		paused?: boolean;
		stopping?: boolean;
		elapsedSeconds?: number;
		onstart?: () => void | Promise<void>;
		onstop?: (complete: boolean) => void;
		onrecordingchange?: (recording: boolean) => void;
		onchunk?: (audio: ArrayBuffer, source: 'mic' | 'tab', origin?: number) => void;
		legacyOrigin?: () => number;
		onpacket?: (source: LiveSourceName, samples: Int16Array) => void;
	} = $props();

	let micEnabled = $state(true);
	let tabAudioEnabled = $state(false);

	let recording = $state(false);
	let status = $state<'idle' | 'recording' | 'error'>('idle');
	let errorMessage = $state('');

	let micStream: MediaStream | null = null;
	let tabStream: MediaStream | null = null;
	let micRecorder: (() => Promise<boolean>) | null = null;
	let tabRecorder: (() => Promise<boolean>) | null = null;
	let legacyDrain: Promise<boolean> | null = null;
	let disposed = false;
	let selectedMicId = $state("");

	let streamCapture: PcmStreamCapture | null = null;
	let draining = $state(false);
	let drainTask: Promise<void> | null = null;
	/** A tail could not be flushed: the next onstop reports an incomplete result. */
	let tailIncomplete = $state(false);

	function streamErrorMessage(err: unknown): string {
		if (err instanceof PcmCaptureError) {
			if (err.code === 'unsupported') {
				return 'Потоковый режим не поддерживается этим браузером (нужен AudioWorklet). Начните обычную сессию.';
			}
			if (err.code === 'worklet_load') {
				return 'Не удалось загрузить аудиомодуль потокового режима. Начните обычную сессию или обновите страницу.';
			}
		}
		return 'Ошибка захвата аудио. Проверьте разрешения.';
	}

	/** v2: flush the trailing partial packet before a pause/stop control frame. */
	export function drain(): Promise<void> {
		if (tailIncomplete) return Promise.reject(new LiveDrainError('A source tail was already lost'));
		if (drainTask) return drainTask;
		const capture = streamCapture;
		if (!capture) return Promise.resolve();
		draining = true;
		drainTask = capture
			.drain()
			.finally(() => {
				draining = false;
				drainTask = null;
			});
		return drainTask;
	}

	/** v2: new epoch after the server's `resumed` ack. Never after a lost tail. */
	export function resumeCapture(): void {
		if (tailIncomplete) return;
		streamCapture?.resume();
	}

	/** v2: stop immediately without draining (failure paths). */
	export function halt(): void {
		streamCapture?.halt();
		streamCapture = null;
	}

	/** One lost tail (failed flush or failed send) poisons the whole capture. */
	function failTail(): void {
		tailIncomplete = true;
		void stopStreamRecording();
	}

	$effect(() => {
		const captureMode = mode;
		return () => {
			if (captureMode === 'stream') halt();
			else {
				disposed = true;
				cleanupStreams();
			}
		};
	});

	function formatDuration(total: number): string {
		const h = Math.floor(total / 3600);
		const m = Math.floor((total % 3600) / 60);
		const s = Math.floor(total % 60);
		const mm = String(m).padStart(2, '0');
		const ss = String(s).padStart(2, '0');
		if (h > 0) {
			return `${String(h).padStart(2, '0')}:${mm}:${ss}`;
		}
		return `${mm}:${ss}`;
	}

	function createRecorder(
		stream: MediaStream,
		source: 'mic' | 'tab'
	): () => Promise<boolean> {
		let mimeType = 'audio/webm;codecs=opus';
		if (!MediaRecorder.isTypeSupported(mimeType)) {
			mimeType = 'audio/webm';
		}

		const recorder = new MediaRecorder(stream, { mimeType });

		let headerOnly: Blob | null = null;
		// Последний кластер держим в резерве: следующий чанк включает его
		// ПЕРЕД новыми кластерами — перекрытие ~1.5-3с, чтобы слова на стыке
		// чанков не резались. Сервер вычитает дубль (_dedup_overlap).
		let lastCluster: Blob | null = null;

		// WebM Cluster ID (0x1F43B675) — граница, после которой в первом блобе
		// начинается аудио. Заголовок до неё (EBML/Segment/Tracks) нужен ffmpeg
		// для декодирования каждого следующего кластера.
		function splitHeader(buffer: ArrayBuffer): Blob {
			const bytes = new Uint8Array(buffer);
			for (let i = 0; i + 4 <= bytes.length; i++) {
				if (bytes[i] === 0x1f && bytes[i + 1] === 0x43 && bytes[i + 2] === 0xb6 && bytes[i + 3] === 0x75) {
					return new Blob([bytes.slice(0, i)], { type: mimeType });
				}
			}
			return new Blob([bytes], { type: mimeType });
		}

		const origin = legacyOrigin?.();
		let writes = Promise.resolve();
		let complete = true;
		let expired = false;
		const stopped = new Promise<boolean>((resolve) => {
			// MediaRecorder fires the final dataavailable before stop, but its Blob read is async.
			recorder.onstop = () => { void writes.then(() => resolve(complete)); };
		});
		recorder.onerror = () => { complete = false; };

		recorder.ondataavailable = (e: BlobEvent) => {
			if (e.data.size <= 0) return;
			writes = writes.then(async () => {
				if (disposed || expired) return;
				let buffer: ArrayBuffer;
				if (!headerOnly) {
					// Повторно используем только заголовок WebM, иначе каждый фрагмент
					// начинался бы с первых секунд записи.
					buffer = await e.data.arrayBuffer();
					headerOnly = splitHeader(buffer);
				} else {
					const parts = lastCluster ? [headerOnly, lastCluster, e.data] : [headerOnly, e.data];
					lastCluster = e.data;
					buffer = await new Blob(parts, { type: mimeType }).arrayBuffer();
				}
				if (buffer.byteLength < 100) return;
				if (!disposed && !expired) onchunk?.(buffer, source, origin);
			}).catch((err) => {
				complete = false;
				console.error('Live WebM chunk failed:', err);
			});
		};

		recorder.start(3000);
		return async () => {
			let timer: ReturnType<typeof setTimeout> | undefined;
			try {
				if (recorder.state !== 'inactive') recorder.stop();
				return await Promise.race([
					stopped,
					new Promise<boolean>((resolve) => { timer = setTimeout(() => resolve(false), 5000); })
				]);
			} catch (err) {
				console.error('Live MediaRecorder stop failed:', err);
				return false;
			} finally {
				clearTimeout(timer);
				expired = true;
			}
		};
	}

	export function resumeLegacyCapture(): void {
		// Fresh WebM timestamps on resume; no chunk straddles a pause.
		if (micStream && !micRecorder) {
			micRecorder = createRecorder(micStream, 'mic');
		}
		if (tabStream && !tabRecorder) {
			tabRecorder = createRecorder(tabStream, 'tab');
		}
	}

	async function startRecording(): Promise<void> {
		errorMessage = '';
		status = 'idle';

		if (mode === 'stream') {
			await startStreamRecording();
			return;
		}

		try {
			if (micEnabled) {
				const micConstraints: boolean | MediaTrackConstraints = selectedMicId
					? { deviceId: { exact: selectedMicId } }
					: true;
				micStream = await navigator.mediaDevices.getUserMedia({ audio: micConstraints });
				if (disposed || stopping) { cleanupStreams(); return; }
			}

			if (tabAudioEnabled) {
				const rawStream = await navigator.mediaDevices.getDisplayMedia({
					audio: true,
					video: true  // required by browsers to show picker
				});
				// Extract audio tracks BEFORE stopping video tracks
				const audioTracks = rawStream.getAudioTracks();
				if (audioTracks.length === 0) {
					rawStream.getTracks().forEach(t => t.stop());
					throw new DOMException('No audio track captured', 'NotAllowedError');
				}
				tabStream = new MediaStream(audioTracks);
				rawStream.getVideoTracks().forEach(t => t.stop());
				if (disposed || stopping) { cleanupStreams(); return; }
			}

			if (!micEnabled && !tabAudioEnabled) {
				status = 'error';
				errorMessage = 'Включите хотя бы один источник аудио';
				return;
			}

			onstart?.();
			onrecordingchange?.(true);
			if (!paused) resumeLegacyCapture();
			recording = true;
			status = 'recording';
		} catch (err: unknown) {
			cleanupStreams();
			if (!disposed) onrecordingchange?.(false);
			status = 'error';
			if (err instanceof DOMException && err.message === 'No audio track captured') {
				errorMessage = 'Не удалось захватить звук устройства. Попробуйте выбрать вкладку.';
			} else if (err instanceof DOMException && err.name === 'NotAllowedError') {
				errorMessage = 'Разрешение на захват аудио отклонено';
			} else {
				errorMessage = 'Ошибка захвата аудио. Проверьте разрешения.';
			}
		}
	}

	/** v2: acquire the same devices, then stream PCM through the worklet. */
	async function startStreamRecording(): Promise<void> {
		let micStream: MediaStream | null = null;
		let tabStream: MediaStream | null = null;
		try {
			if (micEnabled) {
				const micConstraints: boolean | MediaTrackConstraints = selectedMicId
					? { deviceId: { exact: selectedMicId } }
					: true;
				micStream = await navigator.mediaDevices.getUserMedia({ audio: micConstraints });
			}

			if (tabAudioEnabled) {
				const rawStream = await navigator.mediaDevices.getDisplayMedia({
					audio: true,
					video: true  // required by browsers to show picker
				});
				// Extract audio tracks BEFORE stopping video tracks
				const audioTracks = rawStream.getAudioTracks();
				if (audioTracks.length === 0) {
					rawStream.getTracks().forEach(t => t.stop());
					throw new DOMException('No audio track captured', 'NotAllowedError');
				}
				tabStream = new MediaStream(audioTracks);
				rawStream.getVideoTracks().forEach(t => t.stop());
			}

			if (!micEnabled && !tabAudioEnabled) {
				status = 'error';
				errorMessage = 'Включите хотя бы один источник аудио';
				return;
			}

			// The page may need the server's `resumed` ack before any audio.
			await onstart?.();

			tailIncomplete = false;
			streamCapture = await PcmStreamCapture.create(
				{ mic: micStream ?? undefined, tab: tabStream ?? undefined },
				{
					maxPacketSamples,
					// A failed send of trailing audio is a lost tail, never a clean stop.
					onPacket: (source, samples) => {
						try {
							onpacket?.(source, samples);
						} catch (err) {
							console.error('Live PCM packet send failed:', err);
							failTail();
						}
					},
					onEnded: () => stopStreamRecording(),
					onDrainFailed: failTail
				}
			);

			recording = true;
			status = 'recording';
			onrecordingchange?.(true);
		} catch (err: unknown) {
			micStream?.getTracks().forEach((t) => t.stop());
			tabStream?.getTracks().forEach((t) => t.stop());
			streamCapture?.halt();
			streamCapture = null;
			status = 'error';
			if (err instanceof DOMException && err.message === 'No audio track captured') {
				errorMessage = 'Не удалось захватить звук устройства. Попробуйте выбрать вкладку.';
			} else if (err instanceof DOMException && err.name === 'NotAllowedError') {
				errorMessage = 'Разрешение на захват аудио отклонено';
			} else {
				errorMessage = streamErrorMessage(err);
			}
		}
	}

	/** v2: local stop. Drains first so the server receives the tail. */
	async function stopStreamRecording(): Promise<void> {
		const capture = streamCapture;
		streamCapture = null;
		const interrupted = tailIncomplete;
		let complete = !interrupted;
		if (capture) {
			if (!interrupted && !drainTask) {
				draining = true;
				drainTask = capture.drain().finally(() => {
					draining = false;
						drainTask = null;
				});
			}
			try {
				if (!interrupted) await drainTask;
			} catch {
				/* the page is told the tail is incomplete */
				complete = false;
			}
			capture.halt();
		}
		recording = false;
		status = 'idle';
		onrecordingchange?.(false);
		const result = complete;
		tailIncomplete = false;
		onstop?.(result);
	}

	export function pauseLegacyCapture(): Promise<boolean> {
		if (legacyDrain) return legacyDrain;
		const stops = [micRecorder?.(), tabRecorder?.()];
		micRecorder = null;
		tabRecorder = null;
		legacyDrain = Promise.all(stops).then((results) => {
			if (results.includes(false)) tailIncomplete = true;
			return !tailIncomplete;
		}).finally(() => { legacyDrain = null; });
		return legacyDrain;
	}

	function cleanupStreams(): void {
		void pauseLegacyCapture();
		micStream?.getTracks().forEach((t) => t.stop());
		tabStream?.getTracks().forEach((t) => t.stop());
		micStream = null;
		tabStream = null;
	}

	export async function stopLegacyCapture(): Promise<boolean> {
		draining = true;
		const complete = await pauseLegacyCapture();
		cleanupStreams();
		recording = false;
		status = 'idle';
		draining = false;
		onrecordingchange?.(false);
		return complete;
	}

	async function stopRecording(): Promise<void> {
		if (mode === 'stream') {
			void stopStreamRecording();
			return;
		}
		onstop?.(await stopLegacyCapture());
	}
</script>

<div class="live-audio-capture">
	{#if !recording}
		<button class="btn-start" onclick={startRecording} type="button" disabled={stopping}>
			<svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
				<path d="M12 1a4 4 0 0 0-4 4v7a4 4 0 0 0 8 0V5a4 4 0 0 0-4-4z" />
				<path d="M19 10v2a7 7 0 0 1-14 0v-2" />
				<line x1="12" y1="19" x2="12" y2="23" />
				<line x1="8" y1="23" x2="16" y2="23" />
			</svg>
			Начать запись
		</button>
	{:else}
		<div class="recording-indicator" class:paused>
			<span class="pulse-dot"></span>
			<span class="timer">{formatDuration(elapsedSeconds)}</span>
			<button class="btn-stop" onclick={stopRecording} type="button" disabled={draining || stopping}>
				<svg viewBox="0 0 24 24" width="18" height="18" fill="currentColor">
					<rect x="6" y="6" width="12" height="12" rx="1" />
				</svg>
				{draining ? 'Завершение…' : paused ? 'Пауза' : 'Стоп'}
			</button>
		</div>
	{/if}

	<div class="source-toggles">
		<label class="toggle" class:active={micEnabled}>
			<input type="checkbox" bind:checked={micEnabled} disabled={recording} />
			<span class="toggle-label">Микрофон</span>
		</label>
		<label class="toggle" class:active={tabAudioEnabled}>
			<input type="checkbox" bind:checked={tabAudioEnabled} disabled={recording} />
			<span class="toggle-label">Звук устройства</span>
		</label>
		{#if micEnabled}
			<MicSelector bind:selectedDeviceId={selectedMicId} disabled={recording} />
		{/if}
		{#if tabAudioEnabled && !recording}
			<small class="device-hint">В диалоге браузера выберите вкладку или экран для захвата звука</small>
		{/if}
	</div>

	{#if status === 'error'}
		<div class="error-message">
			{errorMessage || 'Ошибка захвата аудио. Проверьте разрешения.'}
		</div>
	{/if}
</div>

<style>
	.live-audio-capture {
		display: flex;
		flex-direction: column;
		gap: 12px;
	}

	/* ── Start button ── */
	.btn-start {
		display: inline-flex;
		align-items: center;
		gap: 8px;
		padding: 10px 20px;
		background: var(--color-cta);
		color: #fff;
		border: none;
		border-radius: var(--radius-sm);
		font-size: 15px;
		font-weight: 600;
		cursor: pointer;
		transition: background 0.15s ease;
	}

	.btn-start:hover {
		background: var(--color-cta-hover);
	}

	.btn-start:active {
		background: var(--color-cta-active);
	}

	/* ── Stop button ── */
	.btn-stop {
		display: inline-flex;
		align-items: center;
		gap: 6px;
		padding: 8px 16px;
		background: #EA4335;
		color: #fff;
		border: none;
		border-radius: var(--radius-sm);
		font-size: 14px;
		font-weight: 600;
		cursor: pointer;
		transition: opacity 0.15s ease;
	}

	.btn-stop:hover {
		opacity: 0.9;
	}

	.btn-stop:active {
		opacity: 0.8;
	}

	.btn-stop:disabled {
		opacity: 0.6;
		cursor: progress;
	}

	/* ── Paused (server barrier) ── */
	.recording-indicator.paused .pulse-dot {
		animation: none;
		opacity: 0.4;
		background: var(--color-muted);
	}

	/* ── Recording indicator row ── */
	.recording-indicator {
		display: flex;
		align-items: center;
		gap: 12px;
	}

	/* ── Pulsing dot ── */
	.pulse-dot {
		display: inline-block;
		width: 12px;
		height: 12px;
		border-radius: 50%;
		background: #EA4335;
		animation: pulse 1.2s ease-in-out infinite;
	}

	@keyframes pulse {
		0%,
		100% {
			opacity: 1;
			transform: scale(1);
		}
		50% {
			opacity: 0.4;
			transform: scale(0.75);
		}
	}

	/* ── Timer ── */
	.timer {
		font-family: 'SF Mono', 'Cascadia Code', 'Fira Code', 'Consolas', monospace;
		font-size: 28px;
		font-weight: 700;
		letter-spacing: 0.04em;
		color: var(--color-text);
	}

	/* ── Source toggles ── */
	.source-toggles {
		display: flex;
		gap: 12px;
	}

	.toggle {
		position: relative;
		display: inline-flex;
		align-items: center;
		gap: 8px;
		padding: 6px 14px;
		background: var(--color-card);
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		cursor: pointer;
		font-size: 13px;
		color: var(--color-muted);
		transition: border-color 0.15s ease, color 0.15s ease;
		user-select: none;
	}

	.toggle.active {
		border-color: var(--color-cta);
		color: var(--color-text);
	}

	.toggle input[type='checkbox'] {
		position: absolute;
		width: 1px;
		height: 1px;
		overflow: hidden;
		clip: rect(0 0 0 0);
		white-space: nowrap;
	}

	.toggle:hover {
		border-color: var(--color-cta);
	}

	.toggle input[type='checkbox']:disabled {
		opacity: 0.5;
	}
	.toggle:has(input:disabled) {
		opacity: 0.7;
		cursor: not-allowed;
	}

	.device-hint {
		font-size: 12px;
		color: var(--color-muted);
		margin-top: 2px;
	}

	/* ── Error message ── */
	.error-message {
		padding: 8px 12px;
		background: var(--color-error-bg);
		border: 1px solid var(--color-error-border);
		border-radius: var(--radius-sm);
		color: var(--color-error-text);
		font-size: 13px;
	}
</style>
