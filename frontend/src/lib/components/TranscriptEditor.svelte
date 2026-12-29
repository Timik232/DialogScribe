<script lang="ts">
	import { goto } from '$app/navigation';
	import { untrack } from 'svelte';
	import { fetchApi, fetchApiBlob, ApiError } from '$lib/services/api';
	import { formatDateTime } from '$lib/services/dates';
	import { downloadBlob } from '$lib/services/downloads';
	import { speakerPrefixedText } from '$lib/services/speakerText';
	import { transcriptionStore } from '$lib/stores/transcription';
	import TranscriptOptions from './TranscriptOptions.svelte';
	import {
		normalizeSegments,
		turnAtMark,
		splitSegment,
		mergeSegments,
		replaceText,
		countMatches,
		validateDraft,
		fullTextDiffers,
		prepareVersionRestore
	} from '$lib/services/transcriptEditor';
	import type { Draft, EditorSegment, Highlight, LegacySegment, VersionContent } from '$lib/services/transcriptEditor';

	export interface EditorDetail {
		id: string;
		title: string;
		full_text: string;
		analysis_text: string | null;
		segments_json: LegacySegment[];
		speaker_names: Record<string, string>;
		highlights: Highlight[];
		revision: number;
		has_original: boolean;
		analysis_stale: boolean;
		duration: number;
		language: string;
	}
	interface Version {
		revision: number;
		created_at: string;
	}

	let { detail, onsaved, ondirty }: {
		detail: EditorDetail;
		onsaved: (detail: EditorDetail) => void;
		ondirty: (dirty: boolean) => void;
	} = $props();

	const UNDO_LIMIT = 100;

	function fromDetail(value: EditorDetail): Draft {
		return {
			title: value.title,
			segments: normalizeSegments(value.segments_json, value.full_text, value.duration),
			speaker_names: { ...value.speaker_names },
			highlights: (value.highlights ?? []).map((highlight) => ({ ...highlight }))
		};
	}
	function messageOf(e: unknown, fallback: string): string {
		return e instanceof Error && e.message ? e.message : fallback;
	}
	function isTextField(target: EventTarget | null): boolean {
		return target instanceof HTMLElement && /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName);
	}

	let draft = $state.raw<Draft>(untrack(() => fromDetail(detail)));
	let saved = $state(untrack(() => JSON.stringify(draft)));
	let revision = $state(untrack(() => detail.revision));
	let undoStack = $state.raw<Draft[]>([]);
	let redoStack = $state.raw<Draft[]>([]);
	let busy = $state(false);
	let error = $state('');
	let errors = $state<string[]>([]);
	let conflict = $state(false);
	let mismatch = $state(untrack(() => fullTextDiffers(detail.full_text, draft.segments)));
	let query = $state('');
	let replacement = $state('');
	let newSpeaker = $state('');
	let mergeFrom = $state('');
	let mergeTo = $state('');
	let versions = $state<Version[] | null>(null);
	let pendingRestore = $state.raw<{ version: number; title: string | null | undefined; turns: Draft; fullText: Draft } | null>(null);
	let cleanFillers = $state(false);
	let useDictionary = $state(true);
	let notice = $state('');
	let cursorPositions: Record<number, number> = {};

	let dirty = $derived(JSON.stringify(draft) !== saved);
	let speakers = $derived([...new Set([...Object.keys(draft.speaker_names), ...draft.segments.flatMap((s) => (s.speaker ? [s.speaker] : []))])]);
	let plainText = $derived(draft.segments.map((segment) => segment.text).join('\n'));
	let matches = $derived(countMatches(draft.segments, query));
	let analysisStale = $derived(detail.analysis_stale || (dirty && !!detail.analysis_text));

	$effect(() => {
		ondirty(dirty);
	});

	function change(next: Draft): void {
		if (busy) return;
		applyChange(next);
	}
	function applyChange(next: Draft): void {
		undoStack = [...undoStack.slice(1 - UNDO_LIMIT), draft];
		redoStack = [];
		errors = [];
		draft = next;
	}
	function undo(): void {
		if (busy) return;
		const previous = undoStack.at(-1);
		if (!previous) return;
		redoStack = [...redoStack, draft];
		undoStack = undoStack.slice(0, -1);
		draft = previous;
	}
	function redo(): void {
		if (busy) return;
		const next = redoStack.at(-1);
		if (!next) return;
		undoStack = [...undoStack, draft];
		redoStack = redoStack.slice(0, -1);
		draft = next;
	}
	function onShortcut(event: KeyboardEvent): void {
		if (isTextField(event.target) || !(event.ctrlKey || event.metaKey)) return;
		if (event.key.toLowerCase() === 'z') {
			event.preventDefault();
			if (event.shiftKey) redo();
			else undo();
		} else if (event.key.toLowerCase() === 'y') {
			event.preventDefault();
			redo();
		}
	}

	function rememberCursor(index: number, element: HTMLTextAreaElement): void {
		cursorPositions[index] = element.selectionStart;
	}
	function updateSegment(index: number, patch: Partial<EditorSegment>): void {
		change({ ...draft, segments: draft.segments.map((segment, i) => (i === index ? { ...segment, ...patch } : segment)) });
	}
	function split(index: number): void {
		const segments = [...draft.segments];
		segments.splice(index, 1, ...splitSegment(segments[index], cursorPositions[index] ?? segments[index].text.length));
		change({ ...draft, segments });
	}
	function merge(index: number): void {
		const segments = [...draft.segments];
		segments.splice(index, 2, mergeSegments(segments[index], segments[index + 1]));
		change({ ...draft, segments });
	}
	function addSegment(after: number): void {
		const segments = [...draft.segments];
		const time = segments[after]?.end ?? 0;
		segments.splice(after + 1, 0, { text: '', start: time, end: time });
		change({ ...draft, segments });
	}
	function removeSegment(index: number): void {
		change({ ...draft, segments: draft.segments.filter((_, i) => i !== index) });
	}
	function addSpeaker(): void {
		const name = newSpeaker.trim();
		if (!name) return;
		let id = name;
		let n = 2;
		while (speakers.includes(id)) id = `${name} ${n++}`;
		change({ ...draft, speaker_names: { ...draft.speaker_names, [id]: name } });
		newSpeaker = '';
	}
	function renameSpeaker(id: string, name: string): void {
		change({ ...draft, speaker_names: { ...draft.speaker_names, [id]: name } });
	}
	function mergeSpeakers(): void {
		if (!mergeFrom || !mergeTo || mergeFrom === mergeTo) return;
		const names = { ...draft.speaker_names };
		delete names[mergeFrom];
		change({
			...draft,
			speaker_names: names,
			segments: draft.segments.map((segment) => (segment.speaker === mergeFrom ? { ...segment, speaker: mergeTo } : segment))
		});
		mergeFrom = '';
	}
	function replaceEverywhere(): void {
		change({ ...draft, segments: draft.segments.map((segment) => ({ ...segment, text: replaceText(segment.text, query, replacement) })) });
	}
	function updateHighlight(index: number, patch: Partial<Highlight>): void {
		change({ ...draft, highlights: draft.highlights.map((highlight, i) => (i === index ? { ...highlight, ...patch } : highlight)) });
	}
	function addHighlight(): void {
		change({ ...draft, highlights: [...draft.highlights, { start: 0, end: null, label: '' }] });
	}
	function removeHighlight(index: number): void {
		change({ ...draft, highlights: draft.highlights.filter((_, i) => i !== index) });
	}
	function jumpTo(start: number): void {
		const index = turnAtMark(draft.segments, start);
		if (index < 0) return;
		document.getElementById(`editor-turn-${index}`)?.scrollIntoView({ block: 'center' });
		document.getElementById(`editor-turn-text-${index}`)?.focus();
	}
	function useFullText(): void {
		if (busy) return;
		change({ ...draft, segments: [{ text: detail.full_text, start: 0, end: detail.duration }] });
		mismatch = false;
	}

	function payload(currentRevision: number) {
		return {
			title: draft.title,
			segments: draft.segments,
			speaker_names: draft.speaker_names,
			highlights: draft.highlights,
			revision: currentRevision
		};
	}
	async function save(): Promise<void> {
		if (busy || pendingRestore) return;
		errors = validateDraft(draft.segments, detail.duration);
		if (errors.length) return;
		busy = true;
		error = '';
		conflict = false;
		try {
			const result = await fetchApi<EditorDetail>('PUT', `/api/saved-transcriptions/${detail.id}`, {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(payload(revision))
			});
			adopt(result);
			onsaved(result);
		} catch (e) {
			if (e instanceof ApiError && e.status === 409) conflict = true;
			else error = messageOf(e, 'Не удалось сохранить расшифровку');
		} finally {
			busy = false;
		}
	}
	function adopt(result: EditorDetail): void {
		draft = fromDetail(result);
		saved = JSON.stringify(draft);
		revision = result.revision;
		undoStack = [];
		redoStack = [];
		errors = [];
		conflict = false;
		mismatch = fullTextDiffers(result.full_text, draft.segments);
		pendingRestore = null;
	}
	async function reloadSaved(): Promise<void> {
		if (busy) return;
		if (dirty && !confirm('Заменить несохранённые правки сохранённой версией?')) return;
		busy = true;
		error = '';
		try {
			const result = await fetchApi<EditorDetail>('GET', `/api/saved-transcriptions/${detail.id}`);
			adopt(result);
			onsaved(result);
		} catch (e) {
			error = messageOf(e, 'Не удалось загрузить сохранённую версию');
		} finally {
			busy = false;
		}
	}
	async function overwriteSaved(): Promise<void> {
		if (busy || pendingRestore) return;
		errors = validateDraft(draft.segments, detail.duration);
		if (errors.length) return;
		busy = true;
		error = '';
		try {
			const current = await fetchApi<EditorDetail>('GET', `/api/saved-transcriptions/${detail.id}`);
			const result = await fetchApi<EditorDetail>('PUT', `/api/saved-transcriptions/${detail.id}`, {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify(payload(current.revision))
			});
			adopt(result);
			onsaved(result);
		} catch (e) {
			if (e instanceof ApiError && e.status === 409) error = 'Расшифровка снова изменилась. Загрузите сохранённую версию и перенесите правки.';
			else error = messageOf(e, 'Не удалось перезаписать расшифровку');
		} finally {
			busy = false;
		}
	}
	async function loadVersions(): Promise<void> {
		if (busy) return;
		busy = true;
		error = '';
		try {
			versions = await fetchApi<Version[]>('GET', `/api/saved-transcriptions/${detail.id}/versions`);
		} catch (e) {
			error = messageOf(e, 'Не удалось загрузить историю версий');
		} finally {
			busy = false;
		}
	}
	async function restoreVersion(version: number): Promise<void> {
		if (busy) return;
		busy = true;
		error = '';
		try {
			const result = await fetchApi<VersionContent>('GET', `/api/saved-transcriptions/${detail.id}/versions/${version}`);
			const { turns, fullText } = prepareVersionRestore(result, { title: draft.title, duration: detail.duration });
			if (fullText) pendingRestore = { version, title: result.title, turns, fullText };
			else applyVersion(version, turns);
		} catch (e) {
			error = e instanceof ApiError && e.status === 404 ? 'Эта версия недоступна' : messageOf(e, 'Не удалось загрузить версию');
		} finally {
			busy = false;
		}
	}
	function applyVersion(version: number, next: Draft): void {
		applyChange(next);
		pendingRestore = null;
		mismatch = false;
		if (version === 0) versions = null;
	}
	function chooseVersionText(source: 'fullText' | 'turns'): void {
		if (busy || !pendingRestore) return;
		applyVersion(pendingRestore.version, { ...pendingRestore[source], title: pendingRestore.title ?? draft.title });
	}
	async function postprocess(): Promise<void> {
		if (busy) return;
		busy = true;
		error = '';
		try {
			const result = await fetchApi<{ segments: LegacySegment[] }>('POST', '/api/settings/transcript/preview', {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ segments: draft.segments, clean_fillers: cleanFillers, use_dictionary: useDictionary })
			});
			if (!result.segments.length) {
				error = 'Обработка вернула пустой результат — текст не изменён';
				return;
			}
			applyChange({ ...draft, segments: normalizeSegments(result.segments, '', detail.duration) });
		} catch (e) {
			error = messageOf(e, 'Не удалось обработать текст');
		} finally {
			busy = false;
		}
	}

	function exportData() {
		return { text: plainText, segments: draft.segments, duration: detail.duration, language: detail.language };
	}
	async function copyText(): Promise<void> {
		await navigator.clipboard.writeText(speakerPrefixedText(draft.segments, plainText, draft.speaker_names));
		notice = 'Текст скопирован';
	}
	async function exportFile(format: 'txt' | 'docx'): Promise<void> {
		if (busy) return;
		busy = true;
		error = '';
		try {
			const blob = await fetchApiBlob('POST', '/api/export', {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ data: exportData(), format, filename: 'transcription', speaker_names: draft.speaker_names })
			});
			downloadBlob(blob, `transcription.${format}`);
		} catch (e) {
			error = messageOf(e, 'Не удалось экспортировать');
		} finally {
			busy = false;
		}
	}
	function exportJson(): void {
		downloadBlob(new Blob([JSON.stringify({ title: draft.title, ...exportData(), speaker_names: draft.speaker_names, highlights: draft.highlights }, null, 2)], { type: 'application/json' }), 'transcription.json');
	}
	function openAnalysis(): void {
		if (dirty && !confirm('Открыть анализ с несохранёнными изменениями?')) return;
		transcriptionStore.set({
			text: speakerPrefixedText(draft.segments, plainText, draft.speaker_names),
			segments: draft.segments,
			speaker_names: { ...draft.speaker_names },
			duration: detail.duration,
			language: detail.language
		});
		goto('/analysis');
	}
</script>

<svelte:window
	onbeforeunload={(event) => {
		if (dirty) {
			event.preventDefault();
			event.returnValue = '';
		}
	}}
	onkeydown={onShortcut}
/>

<fieldset class="editor" aria-label="Редактор расшифровки" disabled={busy}>
	<div class="field">
		<label for="editor-title">Название</label>
		<input class="input" id="editor-title" value={draft.title} oninput={(event) => change({ ...draft, title: event.currentTarget.value })} />
	</div>

	{#if analysisStale}
		<p class="notice" role="status">Анализ устарел: текст изменён. Сохраните расшифровку и запустите анализ заново.</p>
	{/if}
	{#if pendingRestore}
		<div class="notice">
			<p role="status">В версии {pendingRestore.version} полный текст отличается от реплик. Выберите, что восстановить в черновике.</p>
			<details>
				<summary>Сравнить текст и реплики версии</summary>
				<label>Полный текст версии<textarea class="input" rows="3" readonly value={pendingRestore.fullText.segments[0].text}></textarea></label>
				<label>Реплики версии<textarea class="input" rows="3" readonly value={pendingRestore.turns.segments.map((segment) => segment.text).join('\n')}></textarea></label>
			</details>
			<div class="row">
				<button class="btn btn-secondary" onclick={() => chooseVersionText('fullText')}>Восстановить полный текст одной репликой</button>
				<button class="btn btn-secondary" onclick={() => chooseVersionText('turns')}>Восстановить реплики с таймкодами</button>
				<button class="btn btn-secondary" onclick={() => (pendingRestore = null)}>Не восстанавливать</button>
			</div>
		</div>
	{:else if mismatch}
		<div class="notice" role="status">
			<p>Сохранённый текст отличается от реплик — старый редактор правил только текст. Выберите, что оставить в редакторе.</p>
			<div class="row">
				<button class="btn btn-secondary" onclick={useFullText}>Взять сохранённый текст одной репликой</button>
				<button class="btn btn-secondary" onclick={() => (mismatch = false)}>Оставить реплики</button>
			</div>
		</div>
	{/if}

	<div class="toolbar">
		<button class="btn btn-primary" onclick={save} disabled={busy || !!pendingRestore || !dirty}>{busy ? 'Сохранение…' : 'Сохранить'}</button>
		<button class="btn btn-secondary" onclick={undo} disabled={busy || !undoStack.length}>Отменить</button>
		<button class="btn btn-secondary" onclick={redo} disabled={busy || !redoStack.length}>Повторить</button>
		<button class="btn btn-secondary" onclick={openAnalysis} disabled={!plainText.trim()}>Открыть анализ</button>
		<span class="status" role="status">{dirty ? 'Есть несохранённые изменения' : 'Все изменения сохранены'}</span>
	</div>

	{#if errors.length}
		<ul class="error-banner" role="alert">
			{#each errors as message}<li>{message}</li>{/each}
		</ul>
	{/if}
	{#if error}<p class="error-banner" role="alert">{error}</p>{/if}
	{#if conflict}
		<div class="error-banner" role="alert">
			Расшифровка изменена в другом окне. Ваши правки остаются в редакторе.
			<div class="row">
				<button class="btn btn-secondary" onclick={reloadSaved} disabled={busy}>Загрузить сохранённую версию</button>
				<button class="btn btn-secondary" onclick={overwriteSaved} disabled={busy || !!pendingRestore}>Перезаписать её моими правками</button>
			</div>
		</div>
	{/if}
	{#if notice}<p class="status" role="status">{notice}</p>{/if}

	<details>
		<summary>Найти и заменить</summary>
		<div class="row">
			<label>Найти<input class="input" bind:value={query} /></label>
			<label>Заменить на<input class="input" bind:value={replacement} /></label>
			<button class="btn btn-secondary" onclick={replaceEverywhere} disabled={!query || !matches}>Заменить всё</button>
			<span class="status">{query ? `Найдено: ${matches}` : ''}</span>
		</div>
	</details>

	<details>
		<summary>Участники</summary>
		{#each speakers as speaker (speaker)}
			<label class="row">Имя участника «{speaker}»
				<input class="input" value={draft.speaker_names[speaker] || speaker} oninput={(event) => renameSpeaker(speaker, event.currentTarget.value)} />
			</label>
		{/each}
		<div class="row">
			<label>Новый участник<input class="input" bind:value={newSpeaker} /></label>
			<button class="btn btn-secondary" onclick={addSpeaker} disabled={!newSpeaker.trim()}>Добавить</button>
		</div>
		<div class="row">
			<label>Объединить<select class="input" bind:value={mergeFrom}><option value="">выберите</option>{#each speakers as speaker (speaker)}<option value={speaker}>{draft.speaker_names[speaker] || speaker}</option>{/each}</select></label>
			<label>С участником<select class="input" bind:value={mergeTo}><option value="">выберите</option>{#each speakers as speaker (speaker)}<option value={speaker}>{draft.speaker_names[speaker] || speaker}</option>{/each}</select></label>
			<button class="btn btn-secondary" onclick={mergeSpeakers} disabled={!mergeFrom || !mergeTo || mergeFrom === mergeTo}>Объединить</button>
		</div>
	</details>

	<details>
		<summary>Важные моменты ({draft.highlights.length})</summary>
		{#each draft.highlights as highlight, index (index)}
			<div class="row">
				<button class="btn btn-secondary" onclick={() => jumpTo(highlight.start)}>Перейти</button>
				<label>Начало, с<input class="input" type="number" min="0" step="0.1" value={highlight.start} oninput={(event) => updateHighlight(index, { start: Number(event.currentTarget.value) })} /></label>
				<label>Конец, с<input class="input" type="number" min="0" step="0.1" value={highlight.end ?? ''} oninput={(event) => updateHighlight(index, { end: event.currentTarget.value === '' ? null : Number(event.currentTarget.value) })} /></label>
				<label>Название<input class="input" value={highlight.label} oninput={(event) => updateHighlight(index, { label: event.currentTarget.value })} /></label>
				<button class="btn btn-secondary" onclick={() => removeHighlight(index)}>Удалить</button>
			</div>
		{/each}
		<button class="btn btn-secondary" onclick={addHighlight}>Добавить момент</button>
	</details>

	<details>
		<summary>Обработка и версии</summary>
		<TranscriptOptions bind:cleanFillers bind:useDictionary />
		<div class="row">
			<button class="btn btn-secondary" onclick={postprocess} disabled={busy || (!cleanFillers && !useDictionary)}>Применить обработку к репликам</button>
			<button class="btn btn-secondary" onclick={loadVersions} disabled={busy}>{busy && versions === null ? 'Загрузка…' : 'История версий'}</button>
			{#if detail.has_original}<button class="btn btn-secondary" onclick={() => restoreVersion(0)} disabled={busy}>Восстановить оригинал</button>{/if}
		</div>
		{#if versions}
			{#if versions.length === 0}<p class="status">Версий пока нет.</p>{/if}
			{#each versions as version (version.revision)}
				<div class="row">
					<span class="status">Версия {version.revision}{version.revision === 0 ? ' (оригинал)' : ''} · {formatDateTime(version.created_at)}</span>
					<button class="btn btn-secondary" onclick={() => restoreVersion(version.revision)} disabled={busy}>Загрузить в редактор</button>
				</div>
			{/each}
		{/if}
	</details>

	<details>
		<summary>Экспорт</summary>
		<div class="row">
			<button class="btn btn-secondary" onclick={copyText}>Скопировать текст</button>
			<button class="btn btn-secondary" onclick={() => exportFile('txt')} disabled={busy}>Скачать TXT</button>
			<button class="btn btn-secondary" onclick={() => exportFile('docx')} disabled={busy}>Скачать DOCX</button>
			<button class="btn btn-secondary" onclick={exportJson}>Скачать JSON</button>
		</div>
	</details>

	<div class="turns">
		<h3>Реплики</h3>
		{#each draft.segments as segment, index (index)}
			<div class="turn" id={`editor-turn-${index}`}>
				<div class="row">
					<label>Начало, с<input class="input" type="number" min="0" step="0.1" value={segment.start} oninput={(event) => updateSegment(index, { start: Number(event.currentTarget.value) })} /></label>
					<label>Конец, с<input class="input" type="number" min="0" step="0.1" value={segment.end} oninput={(event) => updateSegment(index, { end: Number(event.currentTarget.value) })} /></label>
					<label>Участник<select class="input" value={segment.speaker ?? ''} onchange={(event) => updateSegment(index, { speaker: event.currentTarget.value || undefined })}><option value="">Не указан</option>{#each speakers as speaker (speaker)}<option value={speaker}>{draft.speaker_names[speaker] || speaker}</option>{/each}</select></label>
				</div>
				<label for={`editor-turn-text-${index}`}>Текст реплики {index + 1}</label>
				<textarea
					class="input"
					id={`editor-turn-text-${index}`}
					rows="3"
					value={segment.text}
					oninput={(event) => updateSegment(index, { text: event.currentTarget.value })}
					onselect={(event) => rememberCursor(index, event.currentTarget)}
					onclick={(event) => rememberCursor(index, event.currentTarget)}
					onkeyup={(event) => rememberCursor(index, event.currentTarget)}
				></textarea>
				<div class="row">
					<button class="btn btn-secondary" onclick={() => split(index)}>Разделить у курсора</button>
					<button class="btn btn-secondary" onclick={() => merge(index)} disabled={index === draft.segments.length - 1}>Объединить со следующей</button>
					<button class="btn btn-secondary" onclick={() => addSegment(index)}>Добавить реплику</button>
					<button class="btn btn-secondary" onclick={() => removeSegment(index)}>Удалить реплику</button>
				</div>
			</div>
		{/each}
		{#if draft.segments.length === 0}
			<p class="status">Реплик нет.</p>
			<button class="btn btn-secondary" onclick={() => addSegment(-1)}>Добавить реплику</button>
		{/if}
	</div>
</fieldset>

<style>
	.editor {
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
		min-inline-size: 0;
		margin: 0;
		border: 0;
		padding: 0;
	}
	.toolbar,
	.row {
		display: flex;
		align-items: end;
		flex-wrap: wrap;
		gap: var(--space-2);
	}
	.row > label {
		flex: 1 1 10rem;
	}
	.field,
	label {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
	}
	label,
	.status {
		font-size: var(--text-small);
		color: var(--color-muted);
	}
	.status {
		margin: 0;
	}
	.toolbar .status {
		margin-left: auto;
	}
	.notice {
		margin: 0;
		padding: var(--space-3);
		background: var(--color-bg);
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		font-size: var(--text-small);
	}
	.notice p {
		margin: 0 0 var(--space-2);
	}
	ul.error-banner {
		margin: 0;
		padding-left: 1.25rem;
	}
	.error-banner .row {
		margin-top: var(--space-2);
	}
	details {
		border: 1px solid var(--color-border);
		border-radius: var(--radius-sm);
		padding: var(--space-3);
	}
	summary {
		cursor: pointer;
		font-weight: 600;
	}
	details[open] > *:not(summary) {
		margin-top: var(--space-3);
	}
	.turns {
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
	}
	.turns h3 {
		margin: 0;
	}
	.turn {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		padding: var(--space-3);
		background: var(--color-bg);
		border-radius: var(--radius-sm);
	}
	.turn textarea {
		resize: vertical;
	}
	@media (max-width: 767px) {
		.toolbar .status {
			flex-basis: 100%;
			margin-left: 0;
		}
		.row > label {
			flex-basis: 100%;
		}
	}
</style>
