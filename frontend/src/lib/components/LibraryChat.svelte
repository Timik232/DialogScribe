<script lang="ts">
	import { onMount } from 'svelte';
	import { fetchApi } from '$lib/services/api';
	import { formatDateTime } from '$lib/services/dates';
	import { chatHistory, filterPayload, type ChatMessage, type ChatSource, type LibraryFilters } from '$lib/services/library';

	let { filters, onsource }: { filters: LibraryFilters; onsource: (source: ChatSource) => void } = $props();
	let scope = $state<'all' | 'filtered'>('all');
	let models = $state<Array<{ id: string; name: string; local?: boolean }>>([]);
	let selectedModel = $state('');
	let modelsFailed = $state(false);
	let messages = $state<ChatMessage[]>([]);
	let question = $state('');
	let loading = $state(false);
	let error = $state('');
	let generation = 0;
	let previousFilter = '';
	let invalidDates = $derived(!!filters.from && !!filters.to && filters.from > filters.to);

	async function loadModels(): Promise<void> {
		modelsFailed = false;
		try {
			const data = await fetchApi<{ models: typeof models }>('GET', '/api/models');
			models = data.models ?? [];
		} catch {
			modelsFailed = true;
		}
	}

	onMount(() => { void loadModels(); });

	function reset(): void {
		generation++;
		messages = [];
		loading = false;
		error = '';
	}

	$effect(() => {
		const key = JSON.stringify(filters);
		if (previousFilter && previousFilter !== key && scope === 'filtered') reset();
		previousFilter = key;
	});

	async function send(): Promise<void> {
		const text = question.trim();
		if (!text || text.length > 2000 || loading || (scope === 'filtered' && invalidDates)) return;
		const request = ++generation;
		const history = chatHistory(messages);
		messages = [...messages, { role: 'user', content: text }];
		question = '';
		loading = true;
		error = '';
		try {
			const result = await fetchApi<{ answer: string; meeting_count: number; sources: ChatSource[] }>('POST', '/api/library/chat', {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({
					question: text, history, model: selectedModel || undefined,
					...(scope === 'filtered' ? filterPayload(filters) : {})
				})
			});
			if (generation !== request) return;
			messages = [...messages, { role: 'assistant', content: result.answer, sources: result.sources, meetingCount: result.meeting_count }];
		} catch {
			if (generation !== request) return;
			messages = messages.slice(0, -1);
			question = text;
			error = 'Не удалось получить ответ. Попробуйте ещё раз.';
		} finally {
			if (generation === request) loading = false;
		}
	}
</script>

<section class="chat card" aria-labelledby="library-chat-title">
	<div class="chat-header">
		<div>
			<h2 id="library-chat-title">Вопросы по библиотеке</h2>
			<p class="hint">Поиск охватывает все подходящие встречи; в запрос передаются только найденные фрагменты, а не все тексты.</p>
		</div>
		<button class="btn btn-secondary" type="button" onclick={() => { reset(); question = ''; }} disabled={!messages.length && !loading && !question} >Очистить диалог</button>
	</div>
	<div class="chat-settings">
	<fieldset class="scope">
		<legend>Область поиска</legend>
		<label><input type="radio" name="library-scope" checked={scope === 'all'} onchange={() => { if (scope !== 'all') { scope = 'all'; reset(); } }} /> Все встречи</label>
		<label><input type="radio" name="library-scope" checked={scope === 'filtered'} onchange={() => { if (scope !== 'filtered') { scope = 'filtered'; reset(); } }} /> Текущие фильтры</label>
	</fieldset>
	<label class="model">Модель
		<select id="library-model" class="input" bind:value={selectedModel} disabled={loading}>
			<option value="">По умолчанию</option>
			{#each models as model (model.id)}
				<option value={model.id}>{model.name}{model.local ? ' (локальная)' : ''}</option>
			{/each}
		</select>
	</label>
	</div>
	{#if modelsFailed}
		<p class="hint" role="status">Не удалось загрузить список моделей. <button class="source-link" onclick={loadModels}>Повторить</button></p>
	{/if}
	<div class="thread" aria-live="polite">
		{#if messages.length === 0 && !loading}
			<p class="hint">Задайте вопрос о встречах и уточняйте ответ в диалоге.</p>
		{/if}
		{#each messages as message}
			<article class:question={message.role === 'user'} class="message">
				<strong>{message.role === 'user' ? 'Вы' : 'Ответ'}</strong>
				<p class="answer">
					{#each message.content.split(/(\[\d+\])/g) as part}
						{@const reference = /^\[(\d+)\]$/.exec(part)}
						{@const source = reference ? message.sources?.find((item) => item.number === Number(reference[1])) : undefined}
						{#if source}<button class="reference" type="button" onclick={() => onsource(source)}>{part}</button>{:else}{part}{/if}
					{/each}
				</p>
				{#if message.role === 'assistant'}
					<p class="hint">Найдено встреч: {message.meetingCount}</p>
					{#if message.sources?.length}
						<details>
							<summary>Источники ({message.sources.length})</summary>
							<ol class="sources">
								{#each message.sources as source}
									<li>
										<button class="source-link" type="button" onclick={() => onsource(source)}>[{source.number}] {source.title}</button>
										<span class="hint"> · {formatDateTime(source.created_at)}</span>
										<p>{source.excerpt}</p>
									</li>
								{/each}
							</ol>
						</details>
					{:else}<p class="hint">Подходящих фрагментов не найдено.</p>{/if}
				{/if}
			</article>
		{/each}
		{#if loading}<p class="hint" role="status">Ищу по встречам и готовлю ответ…</p>{/if}
	</div>
	{#if error}<p class="error" role="alert">{error}</p>{/if}
	<form class="composer" onsubmit={(event) => { event.preventDefault(); send(); }}>
		<label for="library-question">Ваш вопрос</label>
		<textarea id="library-question" class="input" rows="3" maxlength="2000" bind:value={question} placeholder="Что обсуждали на встречах?" disabled={loading}></textarea>
		{#if scope === 'filtered' && invalidDates}<p class="error" role="alert">Исправьте диапазон дат для поиска.</p>{/if}
		<div class="composer-actions"><span class="hint">{question.length} / 2000</span><button class="btn btn-primary" type="submit" disabled={loading || !question.trim() || (scope === 'filtered' && invalidDates)}>Спросить</button></div>
	</form>
</section>

<style>
	.chat { display: flex; flex-direction: column; gap: var(--space-4); margin-bottom: var(--space-4); }
	.chat-header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: var(--space-3); }
	h2 { font-size: var(--text-heading); }
	.hint { color: var(--color-muted); font-size: var(--text-small); }
	.chat-settings { display: flex; align-items: center; flex-wrap: wrap; gap: var(--space-4); }
	.model { display: grid; min-width: 0; flex: 1 1 16rem; max-width: 100%; gap: var(--space-2); font-size: var(--text-small); font-weight: 600; }
	.model select { min-width: 0; width: 100%; font-weight: 400; }
	.scope { display: flex; flex-wrap: wrap; gap: var(--space-3); border: 0; min-width: 0; font-size: var(--text-small); }
	.scope legend { font-weight: 600; margin-bottom: var(--space-2); }
	.scope label { display: inline-flex; gap: var(--space-2); align-items: center; }
	.thread { display: flex; flex-direction: column; gap: var(--space-3); }
	.message { background: var(--color-bg); border-radius: var(--radius); padding: var(--space-3); min-width: 0; }
	.message strong { font-size: var(--text-small); }
	.message p { margin-top: var(--space-2); }
	.question { background: var(--color-card); border: 1px solid var(--color-border); }
	.answer { white-space: pre-wrap; overflow-wrap: anywhere; }
	.reference, .source-link { border: 0; padding: 0; background: none; color: var(--color-cta); cursor: pointer; font: inherit; text-decoration: underline; text-underline-offset: 0.15em; }
	details { margin-top: var(--space-2); }
	summary { cursor: pointer; font-size: var(--text-small); }
	.sources { list-style: none; display: flex; flex-direction: column; gap: var(--space-3); margin-top: var(--space-2); overflow-wrap: anywhere; }
	.sources p { white-space: pre-wrap; }
	.composer { display: flex; flex-direction: column; gap: var(--space-2); }
	.composer label { font-size: var(--text-small); font-weight: 600; }
	.composer textarea { resize: vertical; }
	.composer-actions { display: flex; justify-content: space-between; align-items: center; gap: var(--space-2); }
	.error { color: var(--color-error-text); font-size: var(--text-small); }
</style>
