<script lang="ts">
	import AudioUploader from '$lib/components/AudioUploader.svelte';
	import TranscriptOptions from '$lib/components/TranscriptOptions.svelte';
	import SummaryContent from '$lib/components/SummaryContent.svelte';
	import MindmapViewer from '$lib/components/MindmapViewer.svelte';
	import { fetchApi, fetchApiBlob } from '$lib/services/api';
	import { downloadBlob, downloadSummary } from '$lib/services/downloads';
	import { DIARIZATION_MODES, diarizationHint } from '$lib/services/diarizationModes';
	import { authStore } from '$lib/stores/auth';

	interface Template {
		slug: string;
		name: string;
		emoji: string;
	}

	interface ModelInfo {
		id: string;
		name: string;
		local?: boolean;
	}

	interface Segment {
		start: number;
		end: number;
		text: string;
		speaker?: string;
		confidence?: number;
	}

	interface Transcription {
		text: string;
		language: string;
		duration: number;
		segments: Segment[];
	}

	interface AutoflowResult {
		transcription?: Transcription;
		summary?: string;
		mindmap_md?: string;
		action_items?: { action_items?: Array<{ task: string; assignee?: string | null; deadline?: string | null; priority: string }>; decisions?: Array<{ decision: string; context: string }> };
		suggested_steps?: { suggested_steps?: Array<{ step: string; reason: string; category: string }> };
		errors: string[];
		stage_timings: Record<string, number>;
	}

	type StageKey = 'transcribe' | 'summary' | 'insights' | 'mindmap';
	type StageStatus = 'pending' | 'active' | 'done' | 'skipped';

	interface ProgressMessage {
		type?: 'auth_ok' | 'ack' | 'status' | 'progress' | 'complete' | 'error';
		stage: StageKey | 'upload' | 'skipped' | 'complete' | 'error';
		progress?: number;
		message?: string;
		seq?: number;
		session_id?: string;
		skipped_stage?: StageKey;
		code?: string;
		result?: AutoflowResult;
	}

	const SPEAKER_COLORS = [
		'#4285F4', '#EA4335', '#FBBC05', '#34A853',
		'#FF6D01', '#46BDC6', '#7B61FF', '#F538A0'
	];

	const STAGES: Array<{ key: StageKey; label: string; icon: string }> = [
		{ key: 'transcribe', label: 'Транскрибация', icon: '🎤' },
		{ key: 'summary', label: 'Саммари', icon: '📝' },
		{ key: 'insights', label: 'Инсайты', icon: '📋' },
		{ key: 'mindmap', label: 'Майндмэп', icon: '🗺️' }
	];

	const WS_CLOSE_MESSAGES: Record<number, string> = {
		4400: 'Нарушение протокола WebSocket',
		4401: 'Ошибка авторизации WebSocket',
		4403: 'Аккаунт деактивирован',
		4408: 'Таймаут авторизации WebSocket',
		4413: 'Файл слишком большой для обработки'
	};

	function resetStages(): Record<StageKey, StageStatus> {
		return { transcribe: 'pending', summary: 'pending', insights: 'pending', mindmap: 'pending' };
	}

	let selectedFile: File | null = $state(null);
	let templateKey = $state('meeting');
	let diarizationMode = $state('none');
	let denoiseMode = $state('none');
	let cleanFillers = $state(false);
	let useDictionary = $state(true);
	let includeInsights = $state(false);
	let includeSummary = $state(true);
	let includeMindmap = $state(true);
	let selectedModel = $state('');
	let templates: Template[] = $state([]);
	let models: ModelInfo[] = $state([]);

	let loading = $state(false);
	let error = $state('');
	let summaryExportError = $state('');
	let summaryExporting = $state(false);
	let disconnected = $state(false);
	let cancelled = $state(false);

	let stageStatuses: Record<StageKey, StageStatus> = $state(resetStages());
	let progressValue = $state(0);
	let progressMessage = $state('');

	let result: AutoflowResult | null = $state(null);
	let activeSection = $state<'transcription' | 'summary' | 'mindmap' | 'insights'>('transcription');
	let speakerNames: Record<string, string> = $state({});
	let editingSpeaker: string | null = $state(null);
	let editingSpeakerValue = $state('');

	let activeSocket: WebSocket | null = null;
	let uploadDone = false;

	$effect(() => {
		loadTemplates();
		loadModels();
	});

	async function loadTemplates(): Promise<void> {
		try {
			templates = await fetchApi<Template[]>('GET', '/api/templates');
		} catch {
			templates = [];
		}
	}

	async function loadModels(): Promise<void> {
		try {
			const resp = await fetchApi<{ models: ModelInfo[] }>('GET', '/api/models');
			models = resp.models || [];
		} catch {
			models = [];
		}
	}

	function speakerColor(speaker: string | undefined): string {
		if (!speaker) return 'var(--color-muted)';
		const match = speaker.match(/\d+/);
		const idx = match ? parseInt(match[0], 10) - 1 : 0;
		return SPEAKER_COLORS[((idx % SPEAKER_COLORS.length) + SPEAKER_COLORS.length) % SPEAKER_COLORS.length];
	}

	function formatTimestamp(seconds: number): string {
		const h = Math.floor(seconds / 3600);
		const m = Math.floor((seconds % 3600) / 60);
		const s = Math.floor(seconds % 60);
		if (h > 0) return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
		return `${m}:${s.toString().padStart(2, '0')}`;
	}

	function formatDuration(seconds: number): string {
		const h = Math.floor(seconds / 3600);
		const m = Math.floor((seconds % 3600) / 60);
		const s = Math.floor(seconds % 60);
		if (h > 0) return `${h} ч ${m} мин ${s} с`;
		if (m > 0) return `${m} мин ${s} с`;
		return `${s} с`;
	}

	function formatTiming(seconds: number): string {
		if (seconds < 60) return `${seconds.toFixed(1)} с`;
		return `${(seconds / 60).toFixed(1)} мин`;
	}

	function onFileSelected(file: File | null): void {
		selectedFile = file;
		error = '';
	}

	function getAccessToken(): string {
		let token = '';
		authStore.subscribe((s) => (token = s.accessToken))();
		return token;
	}

	function applyStageEvent(msg: ProgressMessage): void {
		if (msg.type !== 'progress' && msg.type !== 'status') return;

		if (msg.stage === 'skipped') {
			if (msg.skipped_stage) stageStatuses[msg.skipped_stage] = 'skipped';
			return;
		}
		const idx = STAGES.findIndex((s) => s.key === msg.stage);
		if (idx === -1) return;
		STAGES.forEach((s, i) => {
			if (i < idx && stageStatuses[s.key] === 'active') stageStatuses[s.key] = 'done';
		});
		stageStatuses[msg.stage as StageKey] = 'active';
	}

	function markRemainingDone(): void {
		STAGES.forEach((s) => {
			if (stageStatuses[s.key] !== 'skipped') stageStatuses[s.key] = 'done';
		});
	}

	function cancelRun(): void {
		if (!activeSocket) return;
		cancelled = true;
		loading = false;
		progressMessage = 'Обработка отменена';
		try {
			if (uploadDone && activeSocket.readyState === WebSocket.OPEN) {
				activeSocket.send(JSON.stringify({ type: 'cancel' }));
			} else {
				activeSocket.close();
			}
		} catch {
			try { activeSocket.close(); } catch { /* socket already closed */ }
		}
	}

	async function startAutoflow(): Promise<void> {
		const file = selectedFile;
		if (!file) return;

		loading = true;
		error = '';
		summaryExportError = '';
		disconnected = false;
		cancelled = false;
		result = null;
		stageStatuses = resetStages();
		progressValue = 0;
		progressMessage = 'Подключение...';
		uploadDone = false;

		try {
			const token = getAccessToken();
			if (!token) {
				error = 'Требуется авторизация';
				loading = false;
				return;
			}

			const fileBuffer = await file.arrayBuffer();

			const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
			const wsUrl = `${wsProtocol}//${window.location.host}/api/autoflow/ws`;
			const ws = new WebSocket(wsUrl);
			ws.binaryType = 'arraybuffer';
			activeSocket = ws;

			ws.onopen = () => {
				ws.send(JSON.stringify({ type: 'auth', token, protocol: 1 }));
			};

			const uploadFile = () => {
				ws.send(JSON.stringify({
					type: 'meta',
					bytes: fileBuffer.byteLength,
					filename: file.name,
					template_key: templateKey,
					diarization_mode: diarizationMode,
					denoise: denoiseMode,
					clean_fillers: cleanFillers,
					use_dictionary: useDictionary,
					include_summary: includeSummary,
					include_mindmap: includeMindmap,
					include_insights: includeInsights,
					model: selectedModel || undefined
				}));
				const chunkSize = 256 * 1024;
				for (let offset = 0; offset < fileBuffer.byteLength; offset += chunkSize) {
					ws.send(fileBuffer.slice(offset, Math.min(offset + chunkSize, fileBuffer.byteLength)));
				}
				uploadDone = true;
				progressMessage = 'Файл отправлен, обработка...';
			};

			ws.onmessage = (event) => {
				const msg: ProgressMessage = JSON.parse(event.data);

				if (msg.type === 'auth_ok') {
					uploadFile();
					return;
				}

				if (msg.type === 'ack') {
					return;
				}

				if (msg.type === 'error' || msg.stage === 'error') {
					error = msg.code === 'limit_exceeded'
						? `⏳ ${msg.message || 'Превышен лимит использования'}`
						: msg.message || 'Неизвестная ошибка';
					loading = false;
					ws.close();
					return;
				}

				if (msg.type === 'complete' || msg.stage === 'complete') {
					result = msg.result || null;
					loading = false;
					progressValue = 1;
					progressMessage = 'Готово!';
					markRemainingDone();
					ws.close();
					return;
				}

				applyStageEvent(msg);
				progressValue = msg.progress ?? progressValue;
				if (msg.message) progressMessage = msg.message;
			};

			ws.onclose = (event) => {
				activeSocket = null;
				if (cancelled) return;
				if (loading && !result) {
					if (event.code in WS_CLOSE_MESSAGES) {
						error = event.reason
							? `${WS_CLOSE_MESSAGES[event.code]}: ${event.reason}`
							: WS_CLOSE_MESSAGES[event.code];
					} else if (event.code !== 1000) {
						disconnected = true;
					}
					loading = false;
				}
			};

			ws.onerror = () => {
				if (loading && !cancelled) {
					disconnected = true;
					loading = false;
				}
			};
		} catch (e: any) {
			error = e?.message || 'Ошибка подключения';
			loading = false;
		}
	}

	function startSpeakerEdit(speaker: string): void {
		editingSpeaker = speaker;
		editingSpeakerValue = speakerNames[speaker] || '';
		setTimeout(() => {
			const input = document.querySelector('.speaker-input') as HTMLInputElement;
			if (input) { input.focus(); input.select(); }
		}, 0);
	}

	function saveSpeakerName(speaker: string): void {
		if (!editingSpeaker) return;
		if (editingSpeakerValue.trim()) {
			speakerNames[speaker] = editingSpeakerValue.trim();
		} else {
			delete speakerNames[speaker];
		}
		editingSpeaker = null;
		editingSpeakerValue = '';
	}

	function cancelSpeakerEdit(): void {
		editingSpeaker = null;
		editingSpeakerValue = '';
	}

	async function downloadExport(format: string, data: any, filename: string): Promise<void> {
		try {
			const blob = await fetchApiBlob('POST', '/api/export', {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					data,
					format,
					filename,
					speaker_names: Object.keys(speakerNames).length > 0 ? speakerNames : undefined
				})
			});

			const extMap: Record<string, string> = {
				txt: '.txt', json: '.json', srt: '.srt',
				vtt: '.vtt', docx: '.docx', pdf: '.pdf'
			};
			const fullName = `${filename}${extMap[format] || '.txt'}`;

			downloadBlob(blob, fullName);
		} catch (e: any) {
			error = e?.message || 'Ошибка экспорта';
		}
	}

	async function exportSummary(format: 'txt' | 'docx' | 'pdf'): Promise<void> {
		const current = result;
		if (!current?.summary || summaryExporting) return;
		summaryExportError = '';
		summaryExporting = true;
		try {
			await downloadSummary(current.summary, format, 'autoflow-summary');
		} catch {
			if (result === current) summaryExportError = 'Не удалось скачать саммари. Попробуйте ещё раз.';
		} finally {
			summaryExporting = false;
		}
	}
</script>

<div class="container page">
	<h1>Автопайплайн</h1>

	<section class="card upload-section">
		<h3>Аудио или видео файл</h3>
		<AudioUploader onfile={onFileSelected} />
		<TranscriptOptions bind:cleanFillers bind:useDictionary />

		<div class="settings-row">
			<div class="field">
				<label for="template">Шаблон саммари</label>
				<select id="template" class="input" bind:value={templateKey}>
					{#each templates as t}
						<option value={t.slug}>{t.emoji} {t.name}</option>
					{/each}
					{#if templates.length === 0}
						<option value="meeting">📋 Встреча</option>
						<option value="lecture">📚 Лекция</option>
						<option value="interview">🎙️ Интервью</option>
						<option value="custom">✏️ Свой</option>
					{/if}
				</select>
			</div>
			<div class="field">
				<label for="diarization">Диаризация</label>
				<select id="diarization" class="input" bind:value={diarizationMode}>
					{#each DIARIZATION_MODES as mode (mode.value)}
						<option value={mode.value}>{mode.label}</option>
					{/each}
				</select>
				<span class="field-hint">{diarizationHint(diarizationMode)}</span>
			</div>
		<div class="field">
			<label for="denoise">Шумоподавление</label>
			<select id="denoise" class="input" bind:value={denoiseMode}>
				<option value="none">Нет</option>
				<option value="light">Лёгкое</option>
				<option value="medium">Среднее</option>
			</select>
		</div>
		<div class="field">
			<label for="model">Модель LLM</label>
			<select id="model" class="input" bind:value={selectedModel}>
				<option value="">По умолчанию</option>
				{#each models as m}
					<option value={m.id}>{m.name}{m.local ? ' (локальная)' : ''}</option>
				{/each}
			</select>
		</div>
		<div class="field checkbox-field">
			<label class="checkbox-label">
				<input type="checkbox" bind:checked={includeSummary} disabled={loading} />
				<span>📝 Саммари</span>
			</label>
		</div>
		<div class="field checkbox-field">
			<label class="checkbox-label">
				<input type="checkbox" bind:checked={includeMindmap} disabled={loading} />
				<span>🗺️ Майндмэп</span>
			</label>
		</div>
		<div class="field checkbox-field">
			<label class="checkbox-label">
				<input type="checkbox" bind:checked={includeInsights} disabled={loading} />
				<span>📋 Инсайты</span>
			</label>
		</div>
	</div>

		<button
			class="btn btn-primary autoflow-btn"
			onclick={startAutoflow}
			disabled={!selectedFile || loading}
		>
			{#if loading}
				<span class="spinner"></span>
				Обработка…
			{:else}
				Запустить автопайплайн
			{/if}
		</button>
	</section>

	{#if error}
		<div class="error-banner">{error}</div>
	{/if}

	{#if disconnected}
		<div class="disconnect-banner">
			<span>⚠️ Соединение потеряно</span>
			<button class="btn btn-secondary" onclick={startAutoflow} disabled={!selectedFile}>
				Переподключить
			</button>
		</div>
	{/if}

	{#if loading || cancelled}
		<section class="card progress-section">
			<div class="stages-row">
				{#each STAGES as stage, i}
					<div
						class="stage-item"
						class:active={stageStatuses[stage.key] === 'active'}
						class:done={stageStatuses[stage.key] === 'done'}
						class:skipped={stageStatuses[stage.key] === 'skipped'}
					>
						<span class="stage-icon">{stage.icon}</span>
						<span class="stage-label">{stage.label}</span>
						<span class="stage-state">
							{stageStatuses[stage.key] === 'skipped'
								? 'отключено'
								: stageStatuses[stage.key] === 'done'
									? 'готово'
									: stageStatuses[stage.key] === 'active'
										? 'выполняется'
										: 'ожидание'}
						</span>
					</div>
					{#if i < STAGES.length - 1}
						<div class="stage-connector" class:filled={stageStatuses[STAGES[i + 1].key] !== 'pending'}></div>
					{/if}
				{/each}
			</div>

			<div class="progress-bar-track">
				<div class="progress-bar-fill" style="width: {progressValue * 100}%"></div>
			</div>

			{#if progressMessage}
				<p class="progress-message">{progressMessage}</p>
			{/if}

			{#if loading}
				<div class="cancel-row">
					<button class="btn btn-secondary cancel-btn" onclick={cancelRun}>
						Отменить обработку
					</button>
				</div>
			{/if}
		</section>
	{/if}

	{#if result}
		<section class="card results-section">
			<div class="results-header">
				<h2>Результаты</h2>
				{#if result.stage_timings}
					<div class="info-bar">
						{#each Object.entries(result.stage_timings) as [key, val]}
							<span class="badge info-badge">{key}: {formatTiming(val)}</span>
						{/each}
					</div>
				{/if}
			</div>

			{#if result.errors.length > 0}
				<div class="error-banner">
					{#each result.errors as err}
						<div>{err}</div>
					{/each}
				</div>
			{/if}

			<div class="tabs">
				<button
					class="tab"
					class:active={activeSection === 'transcription'}
					onclick={() => (activeSection = 'transcription')}
					disabled={!result.transcription}
				>
					<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="btn-icon"><path stroke-linecap="round" stroke-linejoin="round" d="M12 18.75a6 6 0 006-6v-1.5m-6 7.5a6 6 0 01-6-6v-1.5m6 7.5v3.75m-3.75 0h7.5M12 15.75a3 3 0 01-3-3V4.5a3 3 0 116 0v8.25a3 3 0 01-3 3z"/></svg>Транскрипция
				</button>
				<button
					class="tab"
					class:active={activeSection === 'summary'}
					onclick={() => (activeSection = 'summary')}
					disabled={!result.summary}
				>
					<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="btn-icon"><path stroke-linecap="round" stroke-linejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z"/></svg>Саммари
				</button>
				<button
					class="tab"
					class:active={activeSection === 'mindmap'}
					onclick={() => (activeSection = 'mindmap')}
					disabled={!result.mindmap_md}
				>
					<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="btn-icon"><path stroke-linecap="round" stroke-linejoin="round" d="M9 6.75V15m6-6v8.25m.503 3.498l4.875-2.437c.381-.19.622-.58.622-1.006V4.82c0-.836-.88-1.38-1.628-1.006l-3.869 1.934c-.317.159-.69.159-1.006 0L9.503 3.252a1.125 1.125 0 00-1.006 0L3.622 5.689C3.24 5.88 3 6.27 3 6.695V19.18c0 .836.88 1.38 1.628 1.006l3.869-1.934c.317-.159.69-.159 1.006 0l4.994 2.497c.317.158.69.158 1.006 0z"/></svg>Майндмэп
				</button>
				<button
					class="tab"
					class:active={activeSection === 'insights'}
					onclick={() => (activeSection = 'insights')}
					disabled={!result.action_items && !result.suggested_steps}
				>
					<svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" stroke-width="1.5" stroke="currentColor" class="btn-icon"><path stroke-linecap="round" stroke-linejoin="round" d="M9 12h3.75M9 15h3.75M9 18h3.75m3 .75H18a2.25 2.25 0 002.25-2.25V6.108c0-1.135-.845-2.098-1.976-2.192a48.424 48.424 0 00-1.123-.08m-5.801 0c-.065.21-.1.433-.1.664 0 .414.336.75.75.75h4.5a.75.75 0 00.75-.75 2.25 2.25 0 00-.1-.664m-5.8 0A2.251 2.251 0 0113.5 2.25H15c1.012 0 1.867.668 2.15 1.586m-5.8 0c-.376.023-.75.05-1.124.08C9.095 4.01 8.25 4.973 8.25 6.108V8.25m0 0H4.875c-.621 0-1.125.504-1.125 1.125v11.25c0 .621.504 1.125 1.125 1.125h9.75c.621 0 1.125-.504 1.125-1.125V9.375c0-.621-.504-1.125-1.125-1.125H8.25zM6.75 12h.008v.008H6.75V12zm0 3h.008v.008H6.75V15zm0 3h.008v.008H6.75V18z"/></svg>Инсайты
				</button>
			</div>

			{#if activeSection === 'transcription' && result.transcription}
				{@const tr = result.transcription}
				<div class="section-content">
					<div class="info-bar" style="margin-bottom: 0.75rem;">
						<span class="badge info-badge">{formatDuration(tr.duration)}</span>
						<span class="badge info-badge">{tr.language}</span>
						<span class="badge info-badge">{tr.segments.length} сегментов</span>
						{#if (tr.text?.length ?? 0) > 30000}
							<span class="badge long-transcript-badge">📏 Длинная транскрипция — используется поэтапная обработка</span>
						{/if}
					</div>
					<div class="segments-list">
						{#each tr.segments as seg}
							<div class="segment">
								<span class="segment-time">
									[{formatTimestamp(seg.start)} – {formatTimestamp(seg.end)}]
								</span>
								{#if seg.speaker}
									{@const speaker = seg.speaker}
									{#if editingSpeaker === speaker}
										<input
											class="speaker-input"
											type="text"
											bind:value={editingSpeakerValue}
											placeholder={speaker}
											onkeydown={(e) => {
												if (e.key === 'Enter') saveSpeakerName(speaker);
												if (e.key === 'Escape') cancelSpeakerEdit();
											}}
											onblur={() => saveSpeakerName(speaker)}
										/>
									{:else}
										<span
											class="speaker-badge clickable"
											role="button"
											tabindex="0"
											style="color: {speakerColor(speaker)}; border-color: {speakerColor(speaker)}"
											onclick={() => startSpeakerEdit(speaker)}
											onkeydown={(e) => {
												if (e.key === 'Enter' || e.key === ' ') {
													e.preventDefault();
													startSpeakerEdit(speaker);
												}
											}}
											title="Нажмите чтобы переименовать"
										>
											{speakerNames[speaker] || speaker}
										</span>
									{/if}
								{/if}
								<span class="segment-text">{seg.text}</span>
							</div>
						{/each}
					</div>
				</div>
			{/if}

			{#if activeSection === 'summary' && result.summary}
				<div class="section-content">
					<SummaryContent markdown={result.summary} />
				</div>
			{/if}

			{#if activeSection === 'mindmap' && result.mindmap_md}
				<div class="section-content">
					<div class="mindmap-wrapper">
						<MindmapViewer markdown={result.mindmap_md} />
					</div>
				</div>
			{/if}

			{#if activeSection === 'insights' && (result.action_items || result.suggested_steps)}
				<div class="section-content">
					{#if result.action_items?.action_items && result.action_items.action_items.length > 0}
						<div class="insights-block">
							<h4>✅ Задачи</h4>
							<ul class="insights-list">
								{#each result.action_items.action_items as item}
									<li>
										<span class="badge" style="background: {item.priority === 'high' ? '#dc262620' : item.priority === 'medium' ? '#d9770620' : '#9ca3af20'}; color: {item.priority === 'high' ? '#dc2626' : item.priority === 'medium' ? '#d97706' : '#9ca3af'}">{item.priority === 'high' ? 'Высокий' : item.priority === 'medium' ? 'Средний' : 'Низкий'}</span>
										<span>{item.task}</span>
										{#if item.assignee}<span class="badge info-badge">👤 {item.assignee}</span>{/if}
										{#if item.deadline}<span class="badge info-badge">📅 {item.deadline}</span>{/if}
									</li>
								{/each}
							</ul>
						</div>
					{/if}

					{#if result.action_items?.decisions && result.action_items.decisions.length > 0}
						<div class="insights-block">
							<h4>📌 Решения</h4>
							<ul class="insights-list">
								{#each result.action_items.decisions as d}
									<li>
										<strong>{d.decision}</strong>
										<span class="decision-ctx">{d.context}</span>
									</li>
								{/each}
							</ul>
						</div>
					{/if}

					{#if result.suggested_steps?.suggested_steps && result.suggested_steps.suggested_steps.length > 0}
						<div class="insights-block">
							<h4>💡 Рекомендуемые шаги</h4>
							<ol class="insights-list numbered">
								{#each result.suggested_steps.suggested_steps as step}
									<li>
										<span class="badge" style="background: {step.category === 'followup' ? '#2563eb20' : step.category === 'research' ? '#7c3aed20' : step.category === 'communication' ? '#16a34a20' : '#ea580c20'}; color: {step.category === 'followup' ? '#2563eb' : step.category === 'research' ? '#7c3aed' : step.category === 'communication' ? '#16a34a' : '#ea580c'}">{step.category === 'followup' ? 'Фоллоу-ап' : step.category === 'research' ? 'Исследование' : step.category === 'communication' ? 'Коммуникация' : 'Планирование'}</span>
										<strong>{step.step}</strong>
										<span class="step-reason">{step.reason}</span>
									</li>
								{/each}
							</ol>
						</div>
					{/if}
				</div>
			{/if}
		</section>

		<section class="card export-section">
			<h3>Экспорт</h3>

			{#if result.transcription}
				<div class="export-group">
					<span class="export-label">Транскрипция</span>
					<div class="export-buttons">
						<button class="btn btn-secondary" onclick={() => downloadExport('txt', result!.transcription, 'autoflow-transcription')}>TXT</button>
						<button class="btn btn-secondary" onclick={() => downloadExport('json', result!.transcription, 'autoflow-transcription')}>JSON</button>
						<button class="btn btn-secondary" onclick={() => downloadExport('srt', result!.transcription, 'autoflow-transcription')}>SRT</button>
					</div>
				</div>
			{/if}

			{#if result.summary}
				<div class="export-group">
					<span class="export-label">Саммари</span>
					<div class="export-buttons">
						<button class="btn btn-secondary" disabled={summaryExporting} onclick={() => exportSummary('txt')}>TXT</button>
						<button class="btn btn-secondary" disabled={summaryExporting} onclick={() => exportSummary('docx')}>DOCX</button>
						<button class="btn btn-secondary" disabled={summaryExporting} onclick={() => exportSummary('pdf')}>PDF</button>
					</div>
				</div>
				{#if summaryExportError}
					<div class="error-banner" role="alert">{summaryExportError}</div>
				{/if}
			{/if}

			{#if result.mindmap_md}
				<div class="export-group">
					<span class="export-label">Майндмэп</span>
					<div class="export-buttons">
						<button class="btn btn-secondary" onclick={() => downloadBlob(new Blob([result!.mindmap_md!], { type: 'text/plain;charset=utf-8' }), 'autoflow-mindmap.md')}>Markdown</button>
					</div>
				</div>
			{/if}
		</section>
	{/if}
</div>

<style>
	.btn-icon {
		width: 18px;
		height: 18px;
		display: inline-block;
		vertical-align: middle;
		margin-right: 6px;
	}

	.page {
		padding: 1.5rem 1rem 3rem;
	}

	.page h1 {
		margin-bottom: 1.25rem;
	}

	.upload-section {
		display: flex;
		flex-direction: column;
		gap: 1rem;
		margin-bottom: 1rem;
	}

	.settings-row {
		display: flex;
		gap: 1rem;
		flex-wrap: wrap;
	}

	.field {
		display: flex;
		flex-direction: column;
		gap: 0.375rem;
		flex: 1;
		min-width: 180px;
	}

	.field label {
		font-size: 0.8125rem;
		font-weight: 500;
		color: var(--color-muted);
	}

	.field-hint {
		font-size: 0.75rem;
		line-height: 1.3;
		color: var(--color-muted);
	}

	.autoflow-btn {
		align-self: flex-start;
		min-width: 220px;
		height: 42px;
		font-size: 0.9375rem;
		background-color: var(--color-cta);
		border-color: var(--color-cta);
	}

	.autoflow-btn:hover:not(:disabled) {
		filter: brightness(1.1);
	}

	.spinner {
		width: 16px;
		height: 16px;
		border: 2px solid rgba(255, 255, 255, 0.3);
		border-top-color: #fff;
		border-radius: 50%;
		animation: spin 0.6s linear infinite;
	}

	@keyframes spin {
		to { transform: rotate(360deg); }
	}

	.disconnect-banner {
		display: flex;
		align-items: center;
		justify-content: space-between;
		background-color: var(--color-error-bg);
		border: 1px solid var(--color-error-border);
		color: var(--color-error-text);
		border-radius: var(--radius-sm);
		padding: 0.75rem 1rem;
		margin-bottom: 1rem;
		font-size: 0.875rem;
	}

	.progress-section {
		margin-bottom: 1rem;
	}

	.stages-row {
		display: flex;
		align-items: center;
		justify-content: center;
		gap: 0;
		margin-bottom: 1.25rem;
	}

	.stage-item {
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 0.375rem;
		padding: 0.5rem 0.75rem;
		border-radius: var(--radius-sm);
		opacity: 0.45;
		transition: opacity 0.3s, background-color 0.3s;
	}

	.stage-item.active {
		opacity: 1;
		background-color: rgba(33, 160, 56, 0.08);
	}

	.stage-item.done {
		opacity: 0.75;
	}

	.stage-item.done .stage-label::after {
		content: ' ✓';
		color: var(--color-cta);
	}

	.stage-item.skipped {
		opacity: 0.35;
	}

	.stage-item.skipped .stage-label {
		text-decoration: line-through;
	}

	.stage-state {
		font-size: 0.6875rem;
		color: var(--color-muted);
	}

	.stage-item.active .stage-state {
		color: var(--color-cta);
	}

	.cancel-row {
		display: flex;
		justify-content: center;
		margin-top: 0.75rem;
	}

	.cancel-btn {
		height: 36px;
		font-size: 0.8125rem;
	}

	.stage-icon {
		font-size: 1.5rem;
	}

	.stage-label {
		font-size: 0.8125rem;
		font-weight: 500;
		color: var(--color-text);
	}

	.stage-connector {
		width: 48px;
		height: 2px;
		background-color: var(--color-border);
		margin: 0 0.25rem;
		margin-bottom: 1.25rem;
		transition: background-color 0.3s;
	}

	.stage-connector.filled {
		background-color: var(--color-cta);
	}

	.progress-bar-track {
		width: 100%;
		height: 6px;
		background-color: var(--color-bg);
		border-radius: 3px;
		overflow: hidden;
		margin-bottom: 0.75rem;
	}

	.progress-bar-fill {
		height: 100%;
		background-color: var(--color-cta);
		border-radius: 3px;
		transition: width 0.3s ease;
	}

	.progress-message {
		text-align: center;
		font-size: 0.875rem;
		color: var(--color-muted);
		margin: 0;
	}

	.results-section {
		margin-bottom: 1rem;
	}

	.results-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		flex-wrap: wrap;
		gap: 0.75rem;
		margin-bottom: 1rem;
	}

	.results-header h2 {
		margin: 0;
	}

	.info-bar {
		display: flex;
		gap: 0.5rem;
		flex-wrap: wrap;
	}

	.info-badge {
		background-color: var(--color-bg);
		color: var(--color-text);
		border: 1px solid var(--color-border);
	}

	.long-transcript-badge {
		background-color: #eff6ff;
		color: #1d4ed8;
		border: 1px solid #bfdbfe;
	}

	.badge {
		display: inline-block;
		padding: 0.125rem 0.5rem;
		border-radius: 999px;
		font-size: 0.6875rem;
		font-weight: 500;
		white-space: nowrap;
	}

	.tabs {
		display: flex;
		gap: 0;
		border-bottom: 1px solid var(--color-border);
		margin-bottom: 1rem;
	}

	.tab {
		padding: 0.5rem 1rem;
		background: none;
		border: none;
		border-bottom: 2px solid transparent;
		font-size: 0.875rem;
		font-weight: 500;
		color: var(--color-muted);
		cursor: pointer;
		transition: color 0.15s, border-color 0.15s;
		font-family: var(--font-family);
	}

	.tab:hover:not(:disabled) {
		color: var(--color-text);
	}

	.tab.active {
		color: var(--color-cta);
		border-bottom-color: var(--color-cta);
	}

	.tab:disabled {
		opacity: 0.4;
		cursor: not-allowed;
	}

	.section-content {
		min-height: 100px;
	}

	.segments-list {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
	}

	.segment {
		display: flex;
		align-items: baseline;
		gap: 0.5rem;
		padding: 0.5rem 0.75rem;
		border-radius: var(--radius-sm);
		background-color: var(--color-bg);
		line-height: 1.5;
	}

	.segment-time {
		font-size: 0.8125rem;
		color: var(--color-muted);
		white-space: nowrap;
		font-variant-numeric: tabular-nums;
		flex-shrink: 0;
	}

	.speaker-badge {
		font-size: 0.75rem;
		font-weight: 600;
		padding: 0.0625rem 0.5rem;
		border: 1px solid;
		border-radius: 9999px;
		white-space: nowrap;
		flex-shrink: 0;
	}

	.speaker-badge.clickable {
		cursor: pointer;
		transition: opacity 0.15s;
	}

	.speaker-badge.clickable:hover {
		opacity: 0.75;
	}

	.speaker-input {
		font-size: 0.75rem;
		font-weight: 600;
		padding: 0.0625rem 0.375rem;
		border: 1px solid var(--color-cta);
		border-radius: 9999px;
		outline: none;
		width: 80px;
		background: var(--color-card);
	}

	.segment-text {
		font-size: 0.9375rem;
	}


	.mindmap-wrapper {
		background-color: var(--color-bg);
		border-radius: var(--radius-sm);
		padding: 1rem;
		max-height: 600px;
		overflow-y: auto;
	}

	.export-section {
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}

	.export-section h3 {
		margin: 0;
	}

	.export-group {
		display: flex;
		align-items: center;
		gap: 1rem;
		flex-wrap: wrap;
	}

	.export-label {
		font-size: 0.875rem;
		font-weight: 500;
		color: var(--color-muted);
		min-width: 120px;
	}

	.export-buttons {
		display: flex;
		gap: 0.5rem;
		flex-wrap: wrap;
	}

	.error-banner {
		background-color: var(--color-error-bg);
		border: 1px solid var(--color-error-border);
		color: var(--color-error-text);
		border-radius: var(--radius-sm);
		padding: 0.75rem 1rem;
		font-size: 0.875rem;
		margin-bottom: 1rem;
	}

	.checkbox-field {
		display: flex;
		align-items: flex-end;
		min-width: auto;
	}

	.checkbox-label {
		display: flex;
		align-items: center;
		gap: 0.375rem;
		font-size: 0.875rem;
		cursor: pointer;
	}

	.insights-block {
		margin-bottom: 1.25rem;
	}

	.insights-block h4 {
		margin: 0 0 0.5rem;
		font-size: 0.875rem;
	}

	.insights-list {
		list-style: none;
		padding: 0;
		margin: 0;
	}

	.insights-list.numbered {
		list-style: decimal;
		padding-left: 1.5rem;
	}

	.insights-list li {
		padding: 0.5rem 0;
		border-bottom: 1px solid var(--color-border);
		display: flex;
		align-items: baseline;
		gap: 0.5rem;
		flex-wrap: wrap;
	}

	.insights-list li:last-child {
		border-bottom: none;
	}

	.decision-ctx {
		font-size: 0.8125rem;
		color: var(--color-muted);
		width: 100%;
	}

	.step-reason {
		font-size: 0.8125rem;
		color: var(--color-muted);
		width: 100%;
	}
</style>
