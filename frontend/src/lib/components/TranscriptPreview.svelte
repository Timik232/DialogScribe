<script lang="ts">
	import { fetchApi } from '$lib/services/api';

	let { cleanFillers, useDictionary }: { cleanFillers: boolean; useDictionary: boolean } = $props();

	let text = $state('');
	let running = $state(false);
	let error = $state('');
	let result = $state<string | null>(null);

	async function run(): Promise<void> {
		if (running || !text.trim()) return;
		error = '';
		result = null;
		running = true;
		try {
			const response = await fetchApi<{ segments: Array<{ text: string; start: number; end: number }> }>(
				'POST',
				'/api/settings/transcript/preview',
				{
					headers: { 'Content-Type': 'application/json' },
					body: JSON.stringify({
						segments: [{ text, start: 0, end: 0 }],
						clean_fillers: cleanFillers,
						use_dictionary: useDictionary
					})
				}
			);
			result = response.segments.map((segment) => segment.text).join(' ');
		} catch (e) {
			error = e instanceof Error ? e.message : 'Не удалось выполнить проверку.';
		} finally {
			running = false;
		}
	}
</script>

<div class="preview">
	<h3>Проверка обработки</h3>
	<label class="field">Исходный текст
		<textarea class="input" bind:value={text} rows="3"></textarea>
	</label>
	<div class="actions">
		<button class="btn btn-secondary" type="button" disabled={running || !text.trim()} onclick={run}>{running ? 'Проверка...' : 'Проверить текст'}</button>
		<span class="muted">Переключатели берутся с экрана, словарь — только сохранённый на сервере; несохранённые термины не учитываются.</span>
	</div>
	{#if error}<p class="error-banner" role="alert">{error}</p>{/if}
	{#if result !== null}
		<p class="result"><strong>Результат:</strong> {result}</p>
	{/if}
</div>

<style>
	.preview {
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
		margin-top: var(--space-3);
	}
	.preview h3,
	.preview p {
		margin: 0;
	}
	.field {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		font-size: var(--text-small);
		color: var(--color-muted);
		min-width: 0;
	}
	.actions {
		display: flex;
		align-items: center;
		gap: var(--space-2);
		flex-wrap: wrap;
	}
	.muted {
		color: var(--color-muted);
		font-size: var(--text-small);
	}
	.result {
		font-size: var(--text-small);
		overflow-wrap: anywhere;
	}
</style>
