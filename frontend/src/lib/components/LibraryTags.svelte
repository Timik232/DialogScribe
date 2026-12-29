<script lang="ts">
	import { fetchApi } from '$lib/services/api';
	import { addTag } from '$lib/services/library';
	import { untrack } from 'svelte';

	let { id, tags, suggestions, onsaved, ondirty }: {
		id: string; tags: string[]; suggestions: string[]; onsaved: (id: string, tags: string[]) => void; ondirty: (dirty: boolean) => void;
	} = $props();
	let draft = $state(untrack(() => [...tags]));
	let input = $state('');
	let error = $state('');
	let saving = $state(false);
	let dirty = $derived(JSON.stringify(draft) !== JSON.stringify(tags));
	$effect(() => { ondirty(dirty || !!input.trim()); });

	function add(): void {
		const result = addTag(draft, input);
		draft = result.tags;
		error = result.error;
		if (!error) input = '';
	}

	async function save(): Promise<void> {
		if (saving || !dirty) return;
		saving = true;
		error = '';
		try {
			const result = await fetchApi<{ tags: string[] }>('PUT', `/api/saved-transcriptions/${encodeURIComponent(id)}/tags`, {
				headers: { 'Content-Type': 'application/json' },
				body: JSON.stringify({ tags: draft })
			});
			draft = result.tags;
			onsaved(id, result.tags);
		} catch {
			error = 'Не удалось сохранить теги. Попробуйте ещё раз.';
		} finally {
			saving = false;
		}
	}
</script>

<section class="tags">
	<h3>Теги</h3>
	<div class="chips">
		{#each draft as tag}
			<button class="chip" type="button" disabled={saving} onclick={() => draft = draft.filter((item) => item !== tag)} aria-label="Удалить тег {tag}">{tag} ×</button>
		{/each}
	</div>
	<div class="controls">
		<input class="input" list="library-tag-suggestions" bind:value={input} maxlength="41" placeholder="Название тега" aria-label="Название тега" disabled={saving} onkeydown={(event) => { if (event.key === 'Enter') { event.preventDefault(); add(); } }} />
		<datalist id="library-tag-suggestions">
			{#each suggestions as tag}<option value={tag}></option>{/each}
		</datalist>
		<button class="btn btn-secondary" type="button" onclick={add} disabled={saving}>Добавить</button>
		<button class="btn btn-secondary" type="button" onclick={save} disabled={!dirty || saving}>{saving ? 'Сохранение…' : 'Сохранить теги'}</button>
	</div>
	<p class="hint">Не более 20 тегов, до 40 символов каждый.</p>
	{#if error}<p class="error" role="alert">{error}</p>{/if}
</section>

<style>
	.tags { display: flex; flex-direction: column; gap: var(--space-2); }
	h3 { font-size: var(--text-small); }
	.chips, .controls { display: flex; flex-wrap: wrap; gap: var(--space-2); }
	.controls .input { flex: 1 1 12rem; width: auto; }
	.chip { background: var(--color-bg); color: var(--color-text); border: 1px solid var(--color-border); border-radius: var(--radius); padding: var(--space-2); cursor: pointer; overflow-wrap: anywhere; }
	.hint { color: var(--color-muted); font-size: var(--text-small); }
	.error { color: var(--color-error-text); font-size: var(--text-small); }
</style>
