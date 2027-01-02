<script lang="ts">
	import { authStore } from '$lib/stores/auth';
	import { fetchApi } from '$lib/services/api';
	import { LiveHintsClient, LiveNegotiationError, type LiveTranscriptSegment } from '$lib/services/live-hints-api';
	import {
		applyPreview,
		applyTranscript,
		discardPreviews,
		initialStreamState,
		previewText
	} from '$lib/services/live-stream-protocol';
	import { LiveDrainError } from '$lib/workers/pcmWorklet';
	import LiveAudioCapture from '$lib/components/LiveAudioCapture.svelte';
	import TranscriptView from '$lib/components/TranscriptView.svelte';
	import SpeakingStatsBar from '$lib/components/SpeakingStatsBar.svelte';
	import TranscriptOptions from '$lib/components/TranscriptOptions.svelte';
	import LiveHighlights from '$lib/components/LiveHighlights.svelte';
	import { RecordingClock, closeInterval, normalizeSegment, prepareSave, type LiveHighlight } from '$lib/services/live-highlights';

	type PendingDrain = 'none' | 'pause' | 'resume' | 'stop';

	/** Committed segments plus the nonpersistent per-source preview drafts. */
	let stream = $state(initialStreamState());
	let transcriptSegments: LiveTranscriptSegment[] = $derived(stream.segments);
	const previewLines = $derived(previewText(stream));
	const hasPreview = $derived(Boolean(previewLines[1] || previewLines[2]));
	let sessionActive = $state(false);
	let wsConnected = $state(false);
	let sessionStatus: 'idle' | 'connecting' | 'active' | 'error' | 'reconnecting' | 'connection_lost' = $state('idle');
	let wsClient: LiveHintsClient | null = $state(null);
	let capture: LiveAudioCapture | undefined = $state();
	let transcriptContainer: HTMLDivElement | undefined = $state();
	let errorMessage = $state('');
	let errorTimer: ReturnType<typeof setTimeout> | undefined;
	let backpressure = $state({ dropped: 0, invalid: 0, recv: 0, process: 0, recvCap: 0, processCap: 0 });
	let copyState = $state<'idle' | 'ok'>('idle');
	let saveState = $state<'idle' | 'saving' | 'saved' | 'error'>('idle');
	let recordingPaused = $state(false);
	let captureRecording = $state(false);
	let clock = new RecordingClock();
	let sessionOffset = 0;
	let highlights = $state<LiveHighlight[]>([]);
	let activeInterval = $state<number | null>(null);
	let cleanFillers = $state(false);
	let useDictionary = $state(true);
	let savedId = $state<string | null>(null);
	let sessionSeconds = $state(0);
	let sessionTimer: ReturnType<typeof setInterval> | undefined;
	/** 'legacy' = v1 MediaRecorder; 'stream' = negotiated pcm_stream_v2. */
	let audioMode = $state<'legacy' | 'stream'>('legacy');
	let maxPacketSamples = $state(1600);
	let pendingDrain = $state<PendingDrain>('none');
	let streamRefused = $state(false);
	let incomplete = $state(false);
	let legacyInterrupted = false;
	/** A stop requested while a barrier is in flight runs once that barrier settles. */
	let stopQueued = $state(false);

	const backpressureActive = $derived(
		backpressure.dropped > 0 ||
			backpressure.invalid > 0 ||
			(backpressure.recvCap > 0 && backpressure.recv / backpressure.recvCap >= 0.8) ||
			(backpressure.processCap > 0 && backpressure.process / backpressure.processCap >= 0.8)
	);

	const busy = $derived(pendingDrain !== 'none');
	const canMark = $derived(sessionActive && captureRecording && !recordingPaused && !busy);
	/** Do not save while a stop can still add final transcript segments. */
	const canSave = $derived(!sessionActive || (audioMode === 'legacy' && pendingDrain !== 'stop'));

	const totalWords = $derived(
		transcriptSegments.reduce((acc, s) => acc + s.text.trim().split(/\s+/).filter(Boolean).length, 0)
	);
	const wordsPerMinute = $derived(
		sessionSeconds > 0 ? Math.round((totalWords / sessionSeconds) * 60) : 0
	);

	function formatSessionDuration(total: number): string {
		const h = Math.floor(total / 3600);
		const m = Math.floor((total % 3600) / 60);
		const s = Math.floor(total % 60);
		const mm = String(m).padStart(2, '0');
		const ss = String(s).padStart(2, '0');
		return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
	}

	function fullTranscriptText(): string {
		return transcriptSegments.map((s) => `[${s.speaker}] ${s.text}`).join('\n');
	}

	async function copyTranscript(): Promise<void> {
		const text = fullTranscriptText();
		if (!text) return;
		try {
			await navigator.clipboard.writeText(text);
			copyState = 'ok';
			setTimeout(() => (copyState = 'idle'), 2000);
		} catch {
			/* clipboard unavailable */
		}
	}

	async function saveTranscript(): Promise<void> {
		if (saveState === 'saving' || transcriptSegments.length === 0 || !canSave) return;
		saveState = 'saving';
		try {
			const payload = prepareSave(transcriptSegments, highlights, activeInterval, clock.seconds(performance.now()));
			const result = await fetchApi<{ id: string }>('POST', '/api/saved-transcriptions', {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					// Без title: бэкенд генерирует заголовок-суть через LLM.
					// Текст уходит сырым: зачистку паразитов и словарь бэкенд делает один раз при сохранении.
					...payload,
					speaker_names: { user: 'Вы', opponent: 'Оппонент' },
					language: 'ru',
					clean_fillers: cleanFillers,
					use_dictionary: useDictionary
				})
			});
			saveState = 'saved';
			savedId = result.id;
			setTimeout(() => (saveState = 'idle'), 3000);
		} catch (e) {
			console.error('Failed to save transcript:', e);
			saveState = 'error';
			setTimeout(() => (saveState = 'idle'), 3000);
		}
	}

	function pauseClock(): void {
		clock.pause(performance.now());
		sessionSeconds = clock.seconds(performance.now());
	}

	function resumeClock(): void {
		if (captureRecording && !recordingPaused) clock.start(performance.now());
	}

	function handleCaptureChange(recording: boolean): void {
		captureRecording = recording;
		if (recording) resumeClock();
		else pauseClock();
	}

	function finishInterval(): void {
		if (activeInterval === null) return;
		highlights = closeInterval(highlights, activeInterval, clock.seconds(performance.now()));
		activeInterval = null;
	}

	function markPoint(): void {
		if (!canMark || highlights.length >= 500) return;
		highlights = [...highlights, { start: clock.seconds(performance.now()), end: null, label: '' }];
	}

	function toggleInterval(): void {
		if (!canMark) return;
		if (activeInterval !== null) {
			finishInterval();
		} else if (highlights.length < 500) {
			activeInterval = highlights.length;
			highlights = [...highlights, { start: clock.seconds(performance.now()), end: null, label: '' }];
		}
	}

	function updateHighlight(index: number, label: string): void {
		highlights = highlights.map((item, i) => i === index ? { ...item, label: label.slice(0, 200) } : item);
	}

	function removeHighlight(index: number): void {
		highlights = highlights.filter((_, i) => i !== index);
		if (activeInterval === index) activeInterval = null;
		else if (activeInterval !== null && index < activeInterval) activeInterval--;
	}

	$effect(() => {
		transcriptSegments;
		previewLines[1];
		previewLines[2];
		if (transcriptContainer) {
			const list = transcriptContainer.querySelector('.transcript-list');
			if (list) {
				list.scrollTop = list.scrollHeight;
			}
		}
	});

	$effect(() => {
		return () => {
			if (wsClient) {
				wsClient.disconnect();
				wsClient = null;
			}
			capture?.halt();
			if (sessionTimer) clearInterval(sessionTimer);
			sessionActive = false;
			wsConnected = false;
			recordingPaused = false;
			if (errorTimer) clearTimeout(errorTimer);
		};
	});

	function getToken(): string {
		let token = '';
		authStore.subscribe((s) => (token = s.accessToken))();
		return token;
	}

	const INCOMPLETE_MESSAGES = {
		overflow: 'Сервер не успевал обрабатывать аудио — результат неполный. Сохранён только подтверждённый текст.',
		backlog: 'Соединение не успевало передавать аудио — запись остановлена, результат неполный.',
		closed: 'Соединение с сервером прервано — результат неполный. Сохранён только подтверждённый текст.',
		timeout: 'Сервер не подтвердил завершение — результат может быть неполным.',
		incomplete: 'Поток распознавания прерван — результат неполный. Сохранён только подтверждённый текст.',
		legacyIncomplete: 'Аудио обработано не полностью — результат неполный. Доступен только подтверждённый текст.'
	} as const;

	/** Keep committed text, discard drafts and close the failed session. */
	function handleInterruption(reason: keyof typeof INCOMPLETE_MESSAGES): void {
		if (!sessionActive) return;
		pauseClock();
		finishInterval();
		captureRecording = false;
		stream = discardPreviews(stream);
		capture?.halt();
		if (wsClient) {
			wsClient.disconnect();
			wsClient = null;
		}
		if (sessionTimer) {
			clearInterval(sessionTimer);
			sessionTimer = undefined;
		}
		sessionActive = false;
		wsConnected = false;
		recordingPaused = false;
		pendingDrain = 'none';
		stopQueued = false;
		sessionStatus = 'error';
		incomplete = true;
		if (errorTimer) clearTimeout(errorTimer);
		errorMessage = INCOMPLETE_MESSAGES[reason];
	}

	/** Flush the tail, send the control frame, then wait for its ack. */
	async function barrier(kind: 'pause' | 'stop'): Promise<boolean> {
		const client = wsClient;
		if (!client || pendingDrain !== 'none') return false;
		pendingDrain = kind;
		pauseClock();
		try {
			let captured = true;
			if (audioMode === 'legacy') {
				captured = (await capture?.stopLegacyCapture()) ?? true;
			} else {
				await capture?.drain();
			}
			await client.control(kind);
			if (audioMode === 'legacy' && (!captured || legacyInterrupted)) {
				handleInterruption('legacyIncomplete');
				return false;
			}
			stream = discardPreviews(stream);
			return true;
		} catch (err) {
			const code = err instanceof LiveNegotiationError || err instanceof LiveDrainError ? err.code : '';
			// `unknown_type` is an older server that never acknowledges the legacy stop.
			handleInterruption(
				code === 'timeout' || code === 'unknown_type' ? 'timeout' : code === 'closed' ? 'closed'
					: audioMode === 'legacy' ? 'legacyIncomplete' : 'incomplete'
			);
			return false;
		} finally {
			pendingDrain = 'none';
		}
	}

	async function startSession(forceLegacy = false): Promise<void> {
		sessionStatus = 'connecting';
		errorMessage = '';
		incomplete = false;
		legacyInterrupted = false;
		try {
			const token = getToken();
			const client = new LiveHintsClient();

			client.onTranscript = (segment) => {
				stream = applyTranscript(stream, normalizeSegment(segment, sessionOffset));
			};

			client.onPreview = (preview) => {
				if (audioMode === 'stream') stream = applyPreview(stream, preview);
			};

			client.onError = (error) => {
				console.error('Live mode error:', error);
				if (audioMode === 'stream' && error.incomplete === true) {
					handleInterruption(error.code === 'overflow' ? 'overflow' : 'incomplete');
					return;
				}
				errorMessage = String(error.message || 'Произошла ошибка');
				sessionStatus = 'error';
				if (errorTimer) clearTimeout(errorTimer);
				errorTimer = setTimeout(() => {
					errorMessage = '';
				}, 5000);
			};

			client.onStatus = (data) => {
				const status = data.status;
				if (status === 'ready') {
					sessionStatus = 'active';
					wsConnected = true;
				}
				const queues = data.queues as { recv?: number; process?: number } | undefined;
				if (queues) {
					const caps = (data.caps ?? {}) as { recv_queue?: number; process_queue?: number };
					backpressure = {
						dropped: Number(data.dropped ?? 0),
						invalid: Number(data.invalid_chunks ?? 0),
						recv: Number(queues.recv ?? 0),
						process: Number(queues.process ?? 0),
						recvCap: Number(caps.recv_queue ?? 0),
						processCap: Number(caps.process_queue ?? 0)
					};
				}
			};

			client.onReconnecting = () => {
				legacyInterrupted = true;
				sessionStatus = 'reconnecting';
			};

			client.onReconnectFailed = () => {
				sessionStatus = 'connection_lost';
				errorMessage = 'Соединение потеряно';
			};

			client.onStreamClosed = () => {
				if (audioMode === 'stream') handleInterruption('closed');
			};

			client.onBacklog = () => {
				if (audioMode === 'stream') handleInterruption('backlog');
			};

			await client.connect(token);
			// Live-режим: транскрипция без генерации подсказок
			let mode: 'legacy' | 'stream' = 'legacy';
			try {
				const negotiated = await client.startSession('meeting', '', false, !forceLegacy);
				mode = negotiated.kind;
				if (negotiated.kind === 'stream') maxPacketSamples = negotiated.params.maxPacketSamples;
			} catch (err) {
				client.disconnect();
				sessionStatus = 'error';
				if (err instanceof LiveNegotiationError && err.code === 'stream_unavailable') {
					streamRefused = true;
					errorMessage = 'Потоковый режим недоступен: сервер перегружен или не готов. Можно начать обычную сессию — текст будет появляться с задержкой.';
				} else {
					errorMessage = 'Не удалось подключиться';
				}
				return;
			}

			// v1 stays append-only across sessions (HEAD behaviour); only a v2
			// session starts from a clean state.
			if (mode === 'stream') {
				stream = initialStreamState();
				clock = new RecordingClock();
				highlights = [];
				activeInterval = null;
			}
			sessionOffset = clock.seconds(performance.now());
			savedId = null;
			audioMode = mode;
			streamRefused = false;
			stopQueued = false;
			wsClient = client;
			sessionActive = true;
			recordingPaused = false;
			captureRecording = false;
			sessionSeconds = clock.seconds(performance.now());
			sessionTimer = setInterval(() => {
				sessionSeconds = clock.seconds(performance.now());
			}, 250);
		} catch (err) {
			console.error('Failed to start session:', err);
			sessionStatus = 'error';
			errorMessage = 'Не удалось подключиться';
		}
	}

	async function stopSession(): Promise<void> {
		if (sessionActive && wsClient) {
			// A barrier in flight owns the socket: run the stop right after it.
			if (pendingDrain !== 'none') {
				if (pendingDrain !== 'stop') stopQueued = true;
				return;
			}
			if (!(await barrier('stop'))) return;
		}
		pauseClock();
		finishInterval();
		captureRecording = false;
		if (wsClient) {
			wsClient.disconnect();
			wsClient = null;
		}
		capture?.halt();
		if (sessionTimer) {
			clearInterval(sessionTimer);
			sessionTimer = undefined;
		}
		sessionActive = false;
		wsConnected = false;
		recordingPaused = false;
		pendingDrain = 'none';
		sessionStatus = 'idle';
		errorMessage = '';
		if (errorTimer) clearTimeout(errorTimer);
	}

	function toggleSession(): void {
		if (sessionActive) {
			void stopSession();
		} else {
			void startSession();
		}
	}

	function handleAudioChunk(audio: ArrayBuffer, source: 'mic' | 'tab', origin?: number): void {
		// A stopped recorder can still deliver its pre-pause tail.
		if (!wsClient) throw new LiveNegotiationError('closed');
		wsClient.sendAudioChunk(audio, source, origin);
	}

	function handlePcmPacket(source: 'mic' | 'tab', samples: Int16Array): void {
		if (wsClient && !recordingPaused) {
			wsClient.sendPcmPacket(source, samples);
		}
	}

	async function togglePause(): Promise<void> {
		if (busy) return;
		if (audioMode !== 'stream' || !sessionActive) {
			recordingPaused = !recordingPaused;
			if (recordingPaused) {
				pauseClock();
				pendingDrain = 'pause';
				try {
					await capture?.pauseLegacyCapture();
				} finally {
					pendingDrain = 'none';
				}
				if (stopQueued && sessionActive) {
					stopQueued = false;
					void stopSession();
				}
			} else {
				resumeClock();
				if (captureRecording) capture?.resumeLegacyCapture();
			}
			return;
		}
		if (!recordingPaused) {
			if (await barrier('pause')) recordingPaused = true;
			if (stopQueued && sessionActive) {
				stopQueued = false;
				void stopSession();
			}
			return;
		}
		pendingDrain = 'resume';
		try {
			await wsClient?.control('resume');
			wsClient?.beginEpoch();
			capture?.resumeCapture();
			recordingPaused = false;
			resumeClock();
		} catch (err) {
			const code = err instanceof LiveNegotiationError ? err.code : '';
			handleInterruption(code === 'timeout' ? 'timeout' : 'incomplete');
		} finally {
			pendingDrain = 'none';
		}
		if (stopQueued && sessionActive) {
			stopQueued = false;
			void stopSession();
		}
	}

	/** v2: the capture card stopped locally; `complete` is false when its tail was lost. */
	function handleCaptureStopped(complete: boolean): void {
		if (!complete) {
			if (audioMode === 'legacy') void stopSession();
			else handleInterruption('incomplete');
			return;
		}
		if (audioMode === 'stream' && sessionActive && !recordingPaused) {
			void barrier('pause').then(async (ok) => {
				if (ok) recordingPaused = true;
				if (stopQueued && sessionActive) {
					stopQueued = false;
					await stopSession();
				}
			});
		}
	}

	/** v2: no audio may flow before the server's `resumed` ack. */
	async function gateCaptureStart(): Promise<void> {
		if (audioMode === 'stream' && sessionActive && recordingPaused && !busy) {
			pendingDrain = 'resume';
			try {
				await wsClient?.control('resume');
				wsClient?.beginEpoch();
				recordingPaused = false;
			} catch (err) {
				const code = err instanceof LiveNegotiationError ? err.code : '';
				handleInterruption(code === 'timeout' ? 'timeout' : 'incomplete');
				throw err;
			} finally {
				pendingDrain = 'none';
			}
		}
	}

	function handleKeydown(e: KeyboardEvent): void {
		if (e.target instanceof HTMLElement && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
		if (e.code === 'Space' && sessionActive) {
			e.preventDefault();
			void togglePause();
		} else if (e.code === 'Escape' && sessionActive && !recordingPaused) {
			e.preventDefault();
			void stopSession();
		}
	}

	$effect(() => {
		window.addEventListener('keydown', handleKeydown);
		return () => window.removeEventListener('keydown', handleKeydown);
	});
</script>

<div class="live-mode-page">
	<header class="session-header">
		<h1>Live Режим</h1>
		<p class="page-subtitle">Транскрипция в реальном времени — микрофон или звук устройства, без выбора режима</p>

		<div class="header-controls">
			<div class="session-actions">
				<span class="status-badge" class:connected={wsConnected} class:error={sessionStatus === 'error'} class:reconnecting={sessionStatus === 'reconnecting'} class:connection-lost={sessionStatus === 'connection_lost'}>
					{#if sessionStatus === 'idle'}
						Ожидание
					{:else if sessionStatus === 'connecting'}
						Подключение…
					{:else if sessionStatus === 'active'}
						Активно
					{:else if sessionStatus === 'reconnecting'}
						Переподключение…
					{:else if sessionStatus === 'connection_lost'}
						Соединение потеряно
					{:else}
						Ошибка
					{/if}
				</span>
				{#if audioMode === 'stream' && sessionActive}
					<span class="status-badge stream-badge" title="Аудио передаётся непрерывным потоком; черновик виден до подтверждения">
						⚡ Поток
					</span>
				{/if}
				{#if backpressureActive}
					<span
						class="status-badge bp-badge"
						title={`Очереди: ${backpressure.recv}/${backpressure.recvCap} · обработка: ${backpressure.process}/${backpressure.processCap} · отброшено чанков: ${backpressure.dropped} · некорректных: ${backpressure.invalid}`}
					>
						⚠ {backpressure.dropped > 0 ? `отброшено: ${backpressure.dropped}` : 'очередь на пределе'}
					</span>
				{/if}
				{#if sessionActive}
					<span class="status-badge" class:paused={recordingPaused}>⏱ {formatSessionDuration(sessionSeconds)}</span>
					<span class="status-badge">💬 {transcriptSegments.length}</span>
					<span class="status-badge">📝 {totalWords} слов · {wordsPerMinute} сл/мин</span>
					<button
						class="btn btn-secondary btn-pause"
						onclick={() => void togglePause()}
						title="Space"
						disabled={busy}
						data-testid="live-pause"
					>
						{#if pendingDrain === 'pause'}
							⏳ Пауза…
						{:else if pendingDrain === 'resume'}
							⏳ Продолжение…
						{:else if recordingPaused}
							▶ Продолжить
						{:else}
							⏸ Пауза
						{/if}
					</button>
				{/if}
				<button
					class="btn btn-primary session-btn"
					onclick={toggleSession}
					disabled={sessionStatus === 'connecting' || busy}
					data-testid="live-session"
				>
					{#if pendingDrain === 'stop'}
						Завершение…
					{:else if sessionActive}
						Остановить
					{:else}
						Начать сессию
					{/if}
				</button>
			</div>
		</div>
	</header>

	{#if errorMessage}
		<div class="error-banner live-banner" role="alert" data-testid="live-banner">
			<span>{errorMessage}</span>
			{#if streamRefused}
				<button class="btn btn-secondary btn-sm" onclick={() => void startSession(true)} data-testid="live-legacy-session">
					Начать обычную сессию
				</button>
			{/if}
		</div>
	{/if}

	{#if sessionActive}
		<LiveAudioCapture
			bind:this={capture}
			mode={audioMode}
			{maxPacketSamples}
			paused={recordingPaused}
			stopping={audioMode === 'legacy' && pendingDrain === 'stop'}
			onchunk={handleAudioChunk}
			legacyOrigin={() => clock.seconds(performance.now()) - sessionOffset}
			onpacket={handlePcmPacket}
			onstart={gateCaptureStart}
			onstop={handleCaptureStopped}
			onrecordingchange={handleCaptureChange}
			elapsedSeconds={sessionSeconds}
		/>
	{/if}

	<div class="session-content">
		<section class="column transcript-column">
			<div class="column-head">
				<h2 class="column-title">Транскрипция</h2>
				{#if transcriptSegments.length > 0}
					<div class="transcript-actions">
						<button class="btn btn-secondary btn-sm" onclick={copyTranscript} disabled={copyState === 'ok'}>
							{copyState === 'ok' ? '✓ Скопировано' : '⧉ Копировать'}
						</button>
						<button
							class="btn btn-secondary btn-sm"
							onclick={saveTranscript}
							disabled={saveState === 'saving' || saveState === 'saved' || !canSave}
							title={incomplete ? 'Сохранить неполный текст (только подтверждённые фрагменты)' : 'Сохранить текст в Расшифровки (аудио не сохраняется)'}
							data-testid="live-save"
						>
							{saveState === 'saving' ? 'Сохранение…' : saveState === 'saved' ? '✓ Сохранено' : saveState === 'error' ? '✗ Ошибка' : '💾 В Расшифровки'}
						</button>
					</div>
				{/if}
			</div>
			<SpeakingStatsBar segments={transcriptSegments} />
			<LiveHighlights
				{highlights}
				{activeInterval}
				{canMark}
				segments={transcriptSegments}
				onpoint={markPoint}
				oninterval={toggleInterval}
				onlabel={updateHighlight}
				onremove={removeHighlight}
			/>
			<div class="save-options">
				<TranscriptOptions bind:cleanFillers bind:useDictionary />
				{#if savedId}
					<a href={`/transcriptions?edit=${encodeURIComponent(savedId)}`}>Открыть сохранённую расшифровку</a>
				{/if}
			</div>
			<div class="column-body" bind:this={transcriptContainer}>
				{#if transcriptSegments.length > 0}
					<TranscriptView segments={transcriptSegments}>
						{#if hasPreview}
							{@render previewList()}
						{/if}
					</TranscriptView>
				{:else if hasPreview}
					<div class="transcript-view">
						{@render previewList()}
					</div>
				{:else}
					<div class="empty-state">
						<span class="empty-icon">🎤</span>
						<p>Начните запись, чтобы увидеть транскрипцию</p>
					</div>
				{/if}
			</div>
		</section>
	</div>
</div>

{#snippet previewList()}
	<ul class="preview-list" aria-live="polite" data-testid="live-preview">
		{#if previewLines[1]}
			<li class="preview-line" data-source="1">
				<span class="speaker-badge" style="background-color: #4285F4">Вы</span>
				<span class="preview-text">{previewLines[1]}</span>
			</li>
		{/if}
		{#if previewLines[2]}
			<li class="preview-line" data-source="2">
				<span class="speaker-badge" style="background-color: #EA4335">Оппонент</span>
				<span class="preview-text">{previewLines[2]}</span>
			</li>
		{/if}
	</ul>
{/snippet}

<style>
	.live-mode-page {
		min-height: calc(100vh - var(--header-height) - 2rem);
		padding: 1.5rem 1rem 3rem;
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}

	/* ── Header ── */

	.session-header h1 {
		margin: 0 0 0.25rem;
	}

	.page-subtitle {
		margin: 0 0 1rem;
		font-size: 0.875rem;
		color: var(--color-muted);
	}

	.header-controls {
		display: flex;
		gap: 1rem;
		flex-wrap: wrap;
		align-items: flex-start;
		margin-bottom: 0.5rem;
	}

	.session-actions {
		display: flex;
		align-items: center;
		gap: 0.75rem;
		flex-wrap: wrap;
	}

	.status-badge {
		display: inline-flex;
		align-items: center;
		padding: 0.375rem 0.75rem;
		border-radius: 999px;
		font-size: 0.75rem;
		font-weight: 600;
		background: var(--color-bg);
		color: var(--color-muted);
		border: 1px solid var(--color-border);
		white-space: nowrap;
	}

	.status-badge.connected {
		background: rgba(33, 160, 56, 0.1);
		color: var(--color-cta);
		border-color: var(--color-cta);
	}

	.status-badge.error {
		background: var(--color-error-bg);
		color: var(--color-error-text);
		border-color: var(--color-error-border);
	}

	.status-badge.reconnecting {
		background: rgba(234, 179, 8, 0.1);
		color: #b45309;
		border-color: #f59e0b;
	}

	.status-badge.connection-lost {
		background: var(--color-error-bg);
		color: var(--color-error-text);
		border-color: var(--color-error-border);
	}

	.stream-badge {
		background: rgba(33, 150, 243, 0.1);
		color: #1a73e8;
		border-color: #1a73e8;
	}

	.bp-badge {
		background: rgba(234, 179, 8, 0.1);
		color: #b45309;
		border-color: #f59e0b;
	}

	.error-banner {
		padding: 0.625rem 1rem;
		background: var(--color-error-bg);
		color: var(--color-error-text);
		border: 1px solid var(--color-error-border);
		border-radius: var(--radius);
		font-size: 0.875rem;
		line-height: 1.5;
	}

	.live-banner {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 1rem;
		flex-wrap: wrap;
	}

	.session-btn {
		min-width: 160px;
		height: 42px;
		font-size: 0.9375rem;
		background-color: var(--color-cta);
		border-color: var(--color-cta);
		white-space: nowrap;
	}

	.session-btn:hover:not(:disabled) {
		filter: brightness(1.1);
	}

	/* ── Single-column layout ── */

	.session-content {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		flex: 1;
		min-height: 0;
	}

	.column {
		display: flex;
		flex-direction: column;
		background: var(--color-card);
		border-radius: var(--radius);
		padding: 1rem;
		border: 1px solid var(--color-border);
		overflow: hidden;
	}

	.column-title {
		margin: 0 0 0.75rem;
		font-size: 1rem;
		font-weight: 600;
		color: var(--color-text);
		flex-shrink: 0;
	}

	.column-head {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 0.75rem;
		flex-wrap: wrap;
		margin-bottom: 0.75rem;
	}

	.column-head .column-title {
		margin: 0;
	}

	.transcript-actions {
		display: flex;
		gap: 0.5rem;
	}

	.save-options {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: var(--space-3);
		margin: var(--space-3) 0;
	}

	.btn-pause {
		height: 42px;
		white-space: nowrap;
	}

	.status-badge.paused {
		opacity: 0.6;
	}

	.column-body {
		flex: 1;
		overflow-y: auto;
		min-height: 0;
	}

	/* ── Preview draft (nonpersistent, never saved) ── */

	.transcript-view {
		height: 100%;
		display: flex;
		flex-direction: column;
		background-color: var(--color-card);
		border: 1px solid var(--color-border);
		border-radius: var(--radius);
		overflow: hidden;
	}

	.preview-list {
		list-style: none;
		margin: 0;
		padding: 0.25rem 0;
		border-top: 1px dashed var(--color-border);
	}

	.preview-line {
		display: flex;
		align-items: flex-start;
		gap: 10px;
		padding: 8px 16px;
	}

	.preview-line .speaker-badge {
		flex-shrink: 0;
		display: inline-flex;
		align-items: center;
		padding: 2px 10px;
		border-radius: 999px;
		color: #ffffff;
		font-size: 0.75rem;
		font-weight: 600;
		white-space: nowrap;
		line-height: 1.5;
		opacity: 0.75;
	}

	.preview-text {
		flex: 1;
		color: var(--color-muted);
		font-size: 0.875rem;
		line-height: 1.5;
		word-break: break-word;
		font-style: italic;
	}

	.preview-text::after {
		content: '▍';
		margin-left: 2px;
		font-style: normal;
		color: var(--color-cta);
		animation: caret 1s steps(2, start) infinite;
	}

	@keyframes caret {
		to {
			visibility: hidden;
		}
	}

	/* ── Empty state ── */

	.empty-state {
		display: flex;
		flex-direction: column;
		align-items: center;
		justify-content: center;
		height: 100%;
		min-height: 200px;
		color: var(--color-muted);
		text-align: center;
		gap: 0.75rem;
	}

	.empty-icon {
		font-size: 2.5rem;
		opacity: 0.6;
	}

	.empty-state p {
		margin: 0;
		font-size: 0.875rem;
		max-width: 260px;
		line-height: 1.5;
	}
</style>
