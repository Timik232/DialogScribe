<script lang="ts">
	import { formatDateTime, parseServerDate } from '$lib/services/dates';
	import { fetchApi } from '$lib/services/api';
	import { beforeNavigate, replaceState } from '$app/navigation';
	import { page } from '$app/state';
	import { onMount } from 'svelte';
	import TranscriptEditor, { type EditorDetail } from '$lib/components/TranscriptEditor.svelte';
	import LibraryChat from '$lib/components/LibraryChat.svelte';
	import LibraryTags from '$lib/components/LibraryTags.svelte';
	import { listParams, MAX_LIBRARY_TAGS, type LibraryFilters, type ChatSource } from '$lib/services/library';
	import { tick } from 'svelte';

	interface TranscriptionDetail extends EditorDetail {
		share_id: string | null;
		share_expires_at: string | null;
		share_revoked_at: string | null;
		created_at: string;
		updated_at: string;
		tags: string[];
	}

	interface TranscriptionListItem {
		id: string;
		title: string;
		duration: number;
		language: string;
		created_at: string;
		share_id: string | null;
		tags: string[];
	}

	interface ShareState {
		share_id: string;
		share_expires_at: string | null;
		share_revoked_at: string | null;
	}

	let transcriptions: TranscriptionListItem[] = $state([]);
	let loading = $state(true);
	let loadingMore = $state(false);
	let totalCount = $state(0);
	let searchQuery = $state('');
	let searchTimeout: ReturnType<typeof setTimeout> | null = null;
	let selectedTags = $state<string[]>([]);
	let availableTags = $state<string[]>([]);
	let dateFrom = $state('');
	let dateTo = $state('');
	let listError = $state('');
	let tagError = $state('');
	let chatOpen = $state(false);
	let listGeneration = 0;
	let detailGeneration = 0;
	let tagDirty = $state(false);
	let filters = $derived<LibraryFilters>({ q: searchQuery, tags: selectedTags, from: dateFrom, to: dateTo });
	let invalidDates = $derived(!!dateFrom && !!dateTo && dateFrom > dateTo);

	let selectedId: string | null = $state(null);
	let selectedDetail: TranscriptionDetail | null = $state(null);
	let editorDirty = $state(false);
	let deleting = $state(false);
	let sharing = $state(false);
	let analyzing = $state(false);
	let expiryChoice = $state('never');
	let customExpiry = $state('');
	let expirySaving = $state(false);
	let revoking = $state(false);
	let toast = $state('');
	let copyAnalysisSuccess = $state(false);
	let analysisPolling = $state(false);
	let analysisPollTimer: ReturnType<typeof setInterval> | null = null;

	onMount(() => {
		loadTranscriptions();
		loadTags();
		const editId = page.url.searchParams.get('edit');
		if (editId) openDetail(editId);
	});

	$effect(() => {
		return () => {
			stopAnalysisPolling();
			if (searchTimeout) clearTimeout(searchTimeout);
			listGeneration++;
			detailGeneration++;
		};
	});

	beforeNavigate((nav) => {
		if (!nav.willUnload && (editorDirty || tagDirty) && !confirm('Уйти без сохранения изменений?')) nav.cancel();
	});

	const PAGE_SIZE = 50;

	async function loadTags() {
		try {
			availableTags = (await fetchApi<{ tags: string[] }>('GET', '/api/library/tags')).tags;
			tagError = '';
		} catch {
			tagError = 'Не удалось загрузить список тегов.';
		}
	}

	async function loadTranscriptions(_query?: string, append = false) {
		if (invalidDates) return;
		const request = ++listGeneration;
		if (append) {
			loadingMore = true;
		} else {
			loading = true;
		}
		try {
			listError = '';
			const params = listParams(filters, PAGE_SIZE, append ? transcriptions.length : 0);
			const data = await fetchApi<{ items: TranscriptionListItem[]; total: number } | TranscriptionListItem[]>(
				'GET',
				`/api/saved-transcriptions?${params.toString()}`
			);
			if (request !== listGeneration) return;
			if (Array.isArray(data)) {
				// старый бэкенд без обёртки
				transcriptions = append ? [...transcriptions, ...data] : data;
				totalCount = data.length;
			} else if (data && Array.isArray(data.items)) {
				transcriptions = append ? [...transcriptions, ...data.items] : data.items;
				totalCount = data.total ?? data.items.length;
			} else {
				if (!append) transcriptions = [];
				totalCount = append ? totalCount : 0;
			}
		} catch (e) {
			if (request !== listGeneration) return;
			console.error('Failed to load transcriptions:', e);
			listError = 'Не удалось загрузить расшифровки. Попробуйте ещё раз.';
		} finally {
			if (request === listGeneration) {
				loading = false;
				loadingMore = false;
			}
		}
	}

	function loadMore(): void {
		if (loading || loadingMore || invalidDates || transcriptions.length >= totalCount) return;
		loadTranscriptions(searchQuery || undefined, true);
	}

	const hasMore = $derived(transcriptions.length < totalCount);

	function onSearchInput() {
		if (searchTimeout) clearTimeout(searchTimeout);
		listGeneration++;
		loading = true;
		loadingMore = false;
		searchTimeout = setTimeout(() => {
			loadTranscriptions(searchQuery || undefined);
		}, 300);
	}

	function changeFilters() {
		if (searchTimeout) clearTimeout(searchTimeout);
		listGeneration++;
		loadingMore = false;
		if (invalidDates) { loading = false; return; }
		loadTranscriptions();
	}

	function clearFilters() {
		searchQuery = '';
		selectedTags = [];
		dateFrom = '';
		dateTo = '';
		changeFilters();
	}

	function formatDuration(seconds: number): string {
		if (!seconds) return '0:00';
		const m = Math.floor(seconds / 60);
		const s = Math.floor(seconds % 60);
		return `${m}:${s.toString().padStart(2, '0')}`;
	}

	async function openDetail(id: string, segmentIndex: number | null = null, sourceRevision: number | null = null) {
		if (selectedDetail?.id === id) {
			if (editorDirty && sourceRevision !== null) {
				showToast('Сохраните изменения, чтобы перейти к фрагменту источника');
			} else if (sourceRevision === selectedDetail.revision && segmentIndex !== null) {
				document.getElementById(`editor-turn-${segmentIndex}`)?.scrollIntoView({ block: 'center' });
				document.getElementById(`editor-turn-text-${segmentIndex}`)?.focus();
			} else if (sourceRevision !== null && sourceRevision !== selectedDetail.revision) {
				showToast('Источник относится к другой версии расшифровки');
			}
			return;
		}
		if (selectedId && (editorDirty || tagDirty) && !confirm('Открыть другую запись без сохранения изменений?')) return;
		const request = ++detailGeneration;
		selectedId = id;
		selectedDetail = null;
		editorDirty = false;
		tagDirty = false;
		stopAnalysisPolling();
		try {
			const data = await fetchApi<TranscriptionDetail>('GET', `/api/saved-transcriptions/${id}`);
			if (request !== detailGeneration) return;
			selectedDetail = data;
			replaceState(`/transcriptions?edit=${encodeURIComponent(id)}`, page.state);
			if (!data.analysis_text && data.full_text) {
				startAnalysisPolling();
			}
			if (segmentIndex !== null && sourceRevision === data.revision) {
				await tick();
				document.getElementById(`editor-turn-${segmentIndex}`)?.scrollIntoView({ block: 'center' });
				document.getElementById(`editor-turn-text-${segmentIndex}`)?.focus();
			} else if (sourceRevision !== null && sourceRevision !== data.revision) showToast('Источник относится к другой версии расшифровки');
		} catch (e) {
			if (request !== detailGeneration) return;
			console.error('Failed to load detail:', e);
			selectedId = null;
			showToast('Не удалось открыть расшифровку');
		}
	}

	function closeDetail(force = false): void {
		if (!force && (editorDirty || tagDirty) && !confirm('Закрыть без сохранения изменений?')) return;
		detailGeneration++;
		stopAnalysisPolling();
		selectedId = null;
		selectedDetail = null;
		editorDirty = false;
		tagDirty = false;
		replaceState('/transcriptions', page.state);
	}

	function tagsSaved(id: string, tags: string[]) {
		if (selectedDetail?.id === id) {
			selectedDetail.tags = tags;
			tagDirty = false;
		}
		const item = transcriptions.find((entry) => entry.id === id);
		if (item) item.tags = tags;
		loadTags();
		loadTranscriptions();
	}

	function openSource(source: ChatSource) {
		openDetail(source.transcription_id, source.segment_index, source.revision);
	}

	function onEditorSaved(detail: EditorDetail): void {
		if (!selectedDetail || selectedDetail.id !== detail.id) return;
		selectedDetail = { ...selectedDetail, ...detail };
		editorDirty = false;
		showToast('Сохранено');
		const idx = transcriptions.findIndex((t) => t.id === detail.id);
		if (idx !== -1) transcriptions[idx].title = detail.title;
	}

	async function deleteTranscription() {
		if (!selectedDetail || deleting) return;
		if (!confirm('Удалить расшифровку?')) return;
		deleting = true;
		try {
			await fetchApi('DELETE', `/api/saved-transcriptions/${selectedDetail.id}`);
			closeDetail(true);
			await loadTranscriptions(searchQuery || undefined);
		} catch (e) {
			console.error('Failed to delete:', e);
		} finally {
			deleting = false;
		}
	}

	async function toggleShare() {
		if (!selectedDetail || sharing) return;
		sharing = true;
		try {
			if (selectedDetail.share_id) {
				await fetchApi('DELETE', `/api/saved-transcriptions/${selectedDetail.id}/share`);
				selectedDetail.share_id = null;
				selectedDetail.share_expires_at = null;
				selectedDetail.share_revoked_at = null;
				showToast('Ссылка удалена');
			} else {
				const data = await fetchApi<{ share_id: string }>('POST', `/api/saved-transcriptions/${selectedDetail.id}/share`);
				selectedDetail.share_id = data.share_id;
				const url = `${window.location.origin}/share/${data.share_id}`;
				await navigator.clipboard.writeText(url);
				showToast('Ссылка скопирована!');
			}
		} catch (e) {
			console.error('Failed to toggle share:', e);
		} finally {
			sharing = false;
		}
	}

	function formatShareExpiry(dateStr: string | null): string {
		if (!dateStr) return 'бессрочно';
		return `до ${formatDateTime(dateStr)}`;
	}

	function shareIsActive(detail: TranscriptionDetail): boolean {
		if (!detail.share_id || detail.share_revoked_at) return false;
		if (!detail.share_expires_at) return true;
		const expiresAt = parseServerDate(detail.share_expires_at);
		// Fail closed like master did (NaN > now): an expiry the server enforces must not look
		// active here because the browser could not parse it.
		return expiresAt !== null && expiresAt.getTime() > Date.now();
	}

	async function applyShareExpiry() {
		if (!selectedDetail || expirySaving) return;
		expirySaving = true;
		try {
			let body: Record<string, unknown> = {};
			if (expiryChoice === '7d') body = { duration_seconds: 7 * 24 * 3600 };
			else if (expiryChoice === '30d') body = { duration_seconds: 30 * 24 * 3600 };
			else if (expiryChoice === 'custom') {
				if (!customExpiry) return;
				body = { expires_at: new Date(customExpiry).toISOString() };
			}
			const data = await fetchApi<ShareState>(
				'PUT',
				`/api/saved-transcriptions/${selectedDetail.id}/share/expiry`,
				{ headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
			);
			selectedDetail.share_expires_at = data.share_expires_at;
			showToast(expiryChoice === 'never' ? 'Срок действия снят' : 'Срок ссылки обновлён');
		} catch (e) {
			console.error('Failed to set share expiry:', e);
			showToast('Не удалось обновить срок');
		} finally {
			expirySaving = false;
		}
	}

	async function softRevokeShare() {
		if (!selectedDetail || revoking) return;
		revoking = true;
		try {
			const data = await fetchApi<ShareState>(
				'POST',
				`/api/saved-transcriptions/${selectedDetail.id}/share/revoke`
			);
			selectedDetail.share_revoked_at = data.share_revoked_at;
			showToast('Ссылка отозвана');
		} catch (e) {
			console.error('Failed to revoke share:', e);
			showToast('Не удалось отозвать');
		} finally {
			revoking = false;
		}
	}

	async function restoreShare() {
		if (!selectedDetail || revoking) return;
		revoking = true;
		try {
			const data = await fetchApi<ShareState>(
				'POST',
				`/api/saved-transcriptions/${selectedDetail.id}/share/unrevoke`
			);
			selectedDetail.share_revoked_at = data.share_revoked_at;
			showToast('Ссылка восстановлена');
		} catch (e) {
			console.error('Failed to restore share:', e);
			showToast('Не удалось восстановить');
		} finally {
			revoking = false;
		}
	}

	async function runAnalysis() {
		stopAnalysisPolling();
		if (!selectedDetail || analyzing) return;
		if (selectedDetail.analysis_text) {
			if (!confirm('Запустить анализ заново? Текущий результат будет заменён.')) return;
		}
		analyzing = true;
		const id = selectedDetail.id;
		const revision = selectedDetail.revision;
		try {
			const data = await fetchApi<{ analysis_text: string }>('POST', `/api/saved-transcriptions/${id}/analyze`);
			if (selectedDetail?.id !== id || selectedDetail.revision !== revision) return;
			selectedDetail.analysis_text = data.analysis_text;
			selectedDetail.analysis_stale = false;
			showToast('Анализ готов');
		} catch (e) {
			console.error('Failed to analyze:', e);
			showToast('Ошибка анализа');
		} finally {
			analyzing = false;
		}
	}

	function startAnalysisPolling() {
		if (analysisPollTimer) clearInterval(analysisPollTimer);
		analysisPolling = true;
		let attempts = 0;
		analysisPollTimer = setInterval(async () => {
			attempts++;
			if (attempts > 20) {
				stopAnalysisPolling();
				return;
			}
			const id = selectedId;
			try {
				const data = await fetchApi<TranscriptionDetail>('GET', `/api/saved-transcriptions/${id}`);
				if (selectedId !== id || !selectedDetail || data.revision !== selectedDetail.revision) return;
				if (data.analysis_text) {
					selectedDetail = { ...selectedDetail, analysis_text: data.analysis_text, analysis_stale: data.analysis_stale };
					stopAnalysisPolling();
				}
			} catch (e) {
				console.error('Polling failed:', e);
			}
		}, 3000);
	}

	function stopAnalysisPolling() {
		if (analysisPollTimer) {
			clearInterval(analysisPollTimer);
			analysisPollTimer = null;
		}
		analysisPolling = false;
	}

	async function copyAnalysisText() {
		if (!selectedDetail?.analysis_text) return;
		try {
			await navigator.clipboard.writeText(selectedDetail.analysis_text);
			copyAnalysisSuccess = true;
			setTimeout(() => { copyAnalysisSuccess = false; }, 2000);
		} catch {
			/* clipboard unavailable */
		}
	}

	function showToast(msg: string) {
		toast = msg;
		setTimeout(() => {
			toast = '';
		}, 3000);
	}

	function shareUrl(): string {
		return `${window.location.origin}/share/${selectedDetail?.share_id ?? ''}`;
	}
</script>

<div class="page">
	<h1>Мои расшифровки</h1>

	<div class="search-bar">
		<input
			type="text"
			class="input"
			placeholder="Поиск расшифровок..."
			bind:value={searchQuery}
			oninput={onSearchInput}
			aria-label="Поиск расшифровок"
		/>
		<div class="filter-row">
			<label>С даты <input class="input" type="date" bind:value={dateFrom} onchange={changeFilters} /></label>
			<label>По дату <input class="input" type="date" bind:value={dateTo} onchange={changeFilters} /></label>
			<label>Тег
				<select class="input" value="" disabled={selectedTags.length >= MAX_LIBRARY_TAGS} onchange={(event) => { const tag = event.currentTarget.value; event.currentTarget.value = ''; if (tag && selectedTags.length < MAX_LIBRARY_TAGS && !selectedTags.includes(tag)) { selectedTags = [...selectedTags, tag]; changeFilters(); } }}>
					<option value="">Выберите тег</option>
					{#each availableTags.filter((tag) => !selectedTags.includes(tag)) as tag}<option value={tag}>{tag}</option>{/each}
				</select>
			</label>
			<button class="btn btn-secondary" onclick={clearFilters}>Сбросить фильтры</button>
		</div>
		{#if selectedTags.length}
			<div class="filter-chips" aria-label="Выбранные теги">
				{#each selectedTags as tag}<button class="filter-chip" onclick={() => { selectedTags = selectedTags.filter((item) => item !== tag); changeFilters(); }} aria-label="Убрать тег {tag}">{tag} ×</button>{/each}
				<span class="filter-hint">{selectedTags.length >= MAX_LIBRARY_TAGS ? 'Выбрано 20 тегов. Уберите один, чтобы выбрать другой.' : 'Все выбранные теги'}</span>
			</div>
		{/if}
		{#if invalidDates}<p class="filter-error" role="alert">Начальная дата позже конечной.</p>{/if}
		{#if tagError}<p class="filter-error" role="alert">{tagError} <button class="text-button" onclick={loadTags}>Повторить</button></p>{/if}
	</div>
	<div class="chat-toggle"><button class="btn btn-secondary" aria-expanded={chatOpen} onclick={() => chatOpen = !chatOpen}>{chatOpen ? 'Скрыть чат по библиотеке' : 'Чат по библиотеке'}</button></div>
	<div hidden={!chatOpen}><LibraryChat {filters} onsource={openSource} /></div>

	{#if invalidDates}
		<div class="empty-state"><p>Исправьте диапазон дат.</p></div>
	{:else if listError}
		<div class="empty-state" role="alert"><p>{listError}</p><button class="btn btn-secondary" onclick={() => loadTranscriptions()}>Повторить</button></div>
	{:else if loading}
		<div class="grid" aria-busy="true">
			{#each Array(6) as _}
				<div class="card transcription-card skeleton-card">
					<div class="skeleton skeleton-title"></div>
					<div class="card-meta">
						<div class="skeleton skeleton-badge"></div>
						<div class="skeleton skeleton-badge"></div>
						<div class="skeleton skeleton-badge short"></div>
					</div>
				</div>
			{/each}
		</div>
	{:else if transcriptions.length === 0}
		<div class="empty-state">
			{#if searchQuery || selectedTags.length || dateFrom || dateTo}
				<p>По выбранным фильтрам ничего не найдено</p>
				<button class="btn btn-secondary" onclick={clearFilters}>Сбросить фильтры</button>
			{:else}
				<p>Нет сохранённых расшифровок</p>
				<a href="/transcribe" class="btn btn-primary">Загрузить файл</a>
				<a href="/live-hints" class="btn btn-secondary">Записать в Live Режиме</a>
			{/if}
		</div>
	{:else}
		<div class="grid">
			{#each transcriptions as item (item.id)}
				<div
					class="card transcription-card"
					role="button"
					tabindex="0"
					onclick={() => openDetail(item.id)}
					onkeydown={(e) => {
						if (e.key === 'Enter' || e.key === ' ') {
							e.preventDefault();
							openDetail(item.id);
						}
					}}
				>
					<h3 class="card-title">{item.title}</h3>
					<div class="card-meta">
						<span class="badge">{formatDateTime(item.created_at)}</span>
						<span class="badge">{formatDuration(item.duration)}</span>
						<span class="badge">{item.language}</span>
					</div>
					{#if item.tags?.length}<div class="card-meta">{#each item.tags as tag}<span class="badge tag-badge">{tag}</span>{/each}</div>{/if}
				</div>
			{/each}
		</div>
		{#if hasMore}
			<div class="load-more">
				<button class="btn btn-secondary" onclick={loadMore} disabled={loadingMore}>
					{loadingMore ? 'Загрузка…' : 'Загрузить ещё'}
				</button>
			</div>
		{/if}
		{#if totalCount > 0}
			<div class="list-counter">Показано {transcriptions.length} из {totalCount}</div>
		{/if}
	{/if}

	{#if selectedId}
		<div
			class="overlay"
			role="dialog"
			aria-modal="true"
			aria-label="Расшифровка"
			tabindex="-1"
			onclick={(e) => {
				if (e.target === e.currentTarget) closeDetail();
			}}
			onkeydown={(e) => {
				if (e.key === 'Escape') closeDetail();
			}}
		>
			{#if selectedDetail}
				<div class="form-card">
					<div class="overlay-header">
						<h2>Расшифровка</h2>
						<button class="close-btn" onclick={() => closeDetail()} aria-label="Закрыть">✕</button>
					</div>
					<p class="overlay-dates">
						Сохранено: {formatDateTime(selectedDetail.created_at)}
						{#if selectedDetail.updated_at && formatDateTime(selectedDetail.updated_at) !== formatDateTime(selectedDetail.created_at)}
							· Изменено: {formatDateTime(selectedDetail.updated_at)}
						{/if}
						· Версия {selectedDetail.revision}
					</p>
					{#key selectedDetail.id}
						<LibraryTags id={selectedDetail.id} tags={selectedDetail.tags ?? []} suggestions={availableTags} onsaved={tagsSaved} ondirty={(value) => tagDirty = value} />
					{/key}

					{#key selectedDetail.id}
						<TranscriptEditor detail={selectedDetail} onsaved={onEditorSaved} ondirty={(value) => (editorDirty = value)} />
					{/key}

					{#if selectedDetail.analysis_text}
						<div class="analysis-section" style="position: relative;">
							<span class="field-label">Анализ</span>
							<button class="copy-btn" onclick={copyAnalysisText} title="Копировать анализ" aria-label="Копировать анализ">
								{#if copyAnalysisSuccess}
									<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
										<polyline points="20 6 9 17 4 12"/>
									</svg>
								{:else}
									<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
										<rect x="9" y="9" width="13" height="13" rx="2" ry="2"/>
										<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>
									</svg>
								{/if}
							</button>
							<div class="analysis-content">{selectedDetail.analysis_text}</div>
						</div>
					{/if}

					{#if analysisPolling}
						<div class="analysis-section" style="opacity: 0.7;">
							<span class="field-label">Анализ</span>
							<div class="analysis-content" style="color: var(--color-muted);">Анализ выполняется, подождите...</div>
						</div>
					{/if}

					<div class="overlay-actions">
						<button class="btn" onclick={runAnalysis} disabled={analyzing || !selectedDetail?.full_text}>
							{analyzing ? 'Анализирую...' : 'Анализировать'}
						</button>

					{#if selectedDetail.share_id}
					<div class="share-info">
						<input
							type="text"
							class="input"
							value={shareUrl()}
							readonly
							aria-label="Ссылка для доступа"
							style="flex:1; font-size: 0.85rem;"
						/>
						<button
							class="btn"
							onclick={async () => {
								await navigator.clipboard.writeText(shareUrl());
								showToast('Ссылка скопирована!');
							}}
						>
							Копировать
						</button>
						<button class="btn" onclick={toggleShare} disabled={sharing}>Удалить ссылку</button>
					</div>
					<div class="share-lifecycle">
						{#if selectedDetail.share_revoked_at}
							<span class="share-status share-status-revoked">Ссылка отозвана — недоступна для открытия</span>
							<button class="btn" onclick={restoreShare} disabled={revoking}>
								{revoking ? '...' : 'Восстановить'}
							</button>
						{:else if !shareIsActive(selectedDetail)}
							<span class="share-status share-status-revoked">Срок ссылки истёк</span>
						{:else}
							<span class="share-status">Ссылка действует ({formatShareExpiry(selectedDetail.share_expires_at)})</span>
							<button class="btn" onclick={softRevokeShare} disabled={revoking}>
								{revoking ? '...' : 'Отозвать'}
							</button>
						{/if}

						<label class="expiry-label" for="expiry-select">Срок действия:</label>
						<select id="expiry-select" class="input expiry-select" bind:value={expiryChoice}>
							<option value="never">Бессрочно</option>
							<option value="7d">7 дней</option>
							<option value="30d">30 дней</option>
							<option value="custom">Своя дата</option>
						</select>
						{#if expiryChoice === 'custom'}
							<input type="datetime-local" class="input expiry-custom" bind:value={customExpiry} />
						{/if}
						<button
							class="btn"
							onclick={applyShareExpiry}
							disabled={expirySaving || (expiryChoice === 'custom' && !customExpiry)}
						>
							{expirySaving ? '...' : 'Применить'}
						</button>
					</div>
				{:else}
						<button class="btn" onclick={toggleShare} disabled={sharing}>
							{sharing ? '...' : 'Поделиться'}
						</button>
					{/if}

					<button class="btn btn-danger" onclick={deleteTranscription} disabled={deleting}>
						{deleting ? 'Удаление...' : 'Удалить'}
					</button>

					<button class="btn" onclick={() => closeDetail()}>Закрыть</button>
					</div>
				</div>
			{:else}
				<div class="form-card">
					<div class="overlay-header">
						<h2>Загрузка…</h2>
						<button class="close-btn" onclick={() => closeDetail(true)} aria-label="Закрыть">✕</button>
					</div>
					<div class="empty">Загрузка данных расшифровки…</div>
				</div>
			{/if}
		</div>
	{/if}

	{#if toast}
		<div class="toast">{toast}</div>
	{/if}
</div>

<style>
	/* Page layout */
	.page {
		max-width: 56rem;
		margin: 0 auto;
		padding: 2rem 1.5rem;
	}

	.page h1 {
		font-size: 1.5rem;
		font-weight: 600;
		margin: 0 0 1rem;
	}

	/* Search */
	.search-bar {
		margin-bottom: 1rem;
	}
	.filter-row, .filter-chips { display: flex; flex-wrap: wrap; align-items: end; gap: var(--space-2); margin-top: var(--space-3); }
	.filter-row label { display: flex; flex: 1 1 10rem; flex-direction: column; gap: var(--space-2); color: var(--color-text); font-size: var(--text-small); }
	.filter-chip { background: var(--color-card); color: var(--color-text); border: 1px solid var(--color-border); border-radius: var(--radius); padding: var(--space-2); cursor: pointer; overflow-wrap: anywhere; }
	.filter-hint { color: var(--color-muted); font-size: var(--text-small); }
	.filter-error { color: var(--color-error-text); margin-top: var(--space-2); font-size: var(--text-small); }
	.text-button { border: 0; background: none; color: var(--color-cta); cursor: pointer; text-decoration: underline; font: inherit; }
	.chat-toggle { margin-bottom: var(--space-4); }

	/* Grid */
	.grid {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(16rem, 1fr));
		gap: 1rem;
	}

	/* Card */
	.transcription-card {
		cursor: pointer;
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		transition: box-shadow 0.15s;
	}

	.transcription-card:hover {
		box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
	}

	.card-title {
		font-weight: 600;
		font-size: 0.9375rem;
		margin: 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}

	.card-meta {
		display: flex;
		gap: 0.5rem;
		flex-wrap: wrap;
	}

	/* Badge */
	.badge {
		font-size: 0.75rem;
		padding: 0.1875rem 0.5rem;
		border-radius: var(--radius-sm);
		background: var(--color-bg);
		color: var(--color-muted);
		border: 1px solid var(--color-border);
		white-space: nowrap;
	}
	.tag-badge { white-space: normal; overflow-wrap: anywhere; max-width: 100%; }

	/* Empty */
	.empty {
		text-align: center;
		padding: 3rem 1rem;
		color: var(--color-muted);
		font-size: 0.9375rem;
	}

	.empty-state {
		text-align: center;
		padding: 3rem 1rem;
		display: flex;
		flex-direction: column;
		align-items: center;
		gap: 1rem;
	}

	.empty-state p {
		color: var(--color-muted);
		font-size: 0.9375rem;
		margin: 0;
	}

	.load-more {
		display: flex;
		justify-content: center;
		margin-top: 1rem;
	}

	.list-counter {
		margin-top: 0.75rem;
		text-align: center;
		font-size: 0.8125rem;
		color: var(--color-muted);
	}

	/* ── Skeleton loaders ── */

	.skeleton-card {
		pointer-events: none;
	}

	.skeleton {
		background: linear-gradient(90deg, var(--color-border) 25%, var(--color-bg) 50%, var(--color-border) 75%);
		background-size: 200% 100%;
		animation: shimmer 1.4s ease-in-out infinite;
		border-radius: var(--radius-sm);
	}

	.skeleton-title {
		height: 1.25rem;
		width: 70%;
		margin-bottom: 0.75rem;
	}

	.skeleton-badge {
		height: 1.5rem;
		width: 5.5rem;
		border-radius: 999px;
	}

	.skeleton-badge.short {
		width: 2.5rem;
	}

	@keyframes shimmer {
		0%,
		100% {
			background-position: 200% 0;
		}
		50% {
			background-position: -200% 0;
		}
	}

	/* Overlay */
	.overlay {
		position: fixed;
		inset: 0;
		background: rgba(0, 0, 0, 0.5);
		display: flex;
		align-items: center;
		justify-content: center;
		z-index: 1000;
		padding: 1rem;
	}

	.form-card {
		background: var(--color-card, var(--color-bg));
		border-radius: var(--radius-md, var(--radius-sm));
		padding: 1.5rem;
		max-width: 48rem;
		width: 100%;
		max-height: 90vh;
		overflow-y: auto;
		display: flex;
		flex-direction: column;
		gap: 1rem;
	}

	.overlay-header {
		display: flex;
		justify-content: space-between;
		align-items: center;
	}

	.overlay-header h2 {
		margin: 0;
		font-size: 1.25rem;
	}

	.close-btn {
		background: none;
		border: none;
		font-size: 1.25rem;
		cursor: pointer;
		color: var(--color-muted);
		padding: 0.25rem;
	}

	/* Analysis */
	.analysis-section {
		margin-top: 0.5rem;
		display: flex;
		flex-direction: column;
		gap: 0.25rem;
	}

	.copy-btn {
		position: absolute;
		top: 0;
		right: 0;
		background: var(--color-card, var(--color-bg));
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		padding: 0.375rem;
		cursor: pointer;
		color: var(--color-muted);
		transition: color 0.15s, border-color 0.15s;
	}

	.copy-btn:hover {
		color: var(--color-cta);
		border-color: var(--color-cta);
	}

	.analysis-section .field-label {
		font-size: 0.8125rem;
		color: var(--color-muted);
		font-weight: 500;
	}

	.analysis-content {
		white-space: pre-wrap;
		word-wrap: break-word;
		max-height: 20rem;
		overflow-y: auto;
		padding: 1rem;
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		font-size: 0.8125rem;
		line-height: 1.6;
	}

	/* Actions */
	.overlay-actions {
		display: flex;
		gap: 0.5rem;
		flex-wrap: wrap;
		align-items: center;
		margin-top: 0.5rem;
	}

	.share-info {
		display: flex;
		gap: 0.5rem;
		align-items: center;
		flex: 1 1 100%;
	}

	.share-lifecycle {
		display: flex;
		gap: 0.5rem;
		align-items: center;
		flex-wrap: wrap;
		flex: 1 1 100%;
		font-size: 0.8125rem;
	}

	.share-status {
		color: var(--color-muted);
	}

	.share-status-revoked {
		color: var(--color-error-text);
	}

	.expiry-label {
		color: var(--color-muted);
	}

	.expiry-select {
		width: auto;
		font-size: 0.8125rem;
		padding: 0.25rem 0.5rem;
	}

	.expiry-custom {
		width: auto;
		font-size: 0.8125rem;
		padding: 0.25rem 0.5rem;
	}

	.btn-danger {
		background: var(--color-error-text);
		color: white;
		border-color: var(--color-error-text);
	}

	.btn-danger:hover:not(:disabled) {
		background: color-mix(in srgb, var(--color-error-text) 85%, black);
	}

	/* Toast */
	.toast {
		position: fixed;
		bottom: 2rem;
		left: 50%;
		transform: translateX(-50%);
		background: var(--color-text);
		color: var(--color-bg);
		padding: 0.5rem 1.25rem;
		border-radius: var(--radius-md, var(--radius-sm));
		font-size: 0.875rem;
		z-index: 2000;
	}
	.overlay-dates {
		margin: 0 0 0.75rem;
		font-size: 0.85rem;
		color: var(--color-muted);
	}
</style>
