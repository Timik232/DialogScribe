<script lang="ts">
	import { onMount } from 'svelte';
	import { loadTranscriptSettings } from '$lib/services/transcriptSettings';

	let { cleanFillers = $bindable(false), useDictionary = $bindable(true) }: {
		cleanFillers?: boolean;
		useDictionary?: boolean;
	} = $props();
	let fillersChanged = false;
	let dictionaryChanged = false;
	let loadError = $state(false);

	onMount(() => {
		let active = true;
		void loadTranscriptSettings().then((settings) => {
			if (!active) return;
			if (!fillersChanged) cleanFillers = settings.clean_fillers;
			if (!dictionaryChanged) useDictionary = settings.use_dictionary;
		}).catch(() => {
			if (active) loadError = true;
		});
		return () => { active = false; };
	});
</script>

<fieldset class="options">
	<legend>Обработка текста</legend>
	<label><input type="checkbox" bind:checked={cleanFillers} onchange={() => fillersChanged = true} /> Удалять слова-паразиты</label>
	<label><input type="checkbox" bind:checked={useDictionary} onchange={() => dictionaryChanged = true} /> Применять личный словарь</label>
	<a href="/profile#transcript-settings">Настроить словарь и значения по умолчанию</a>
	{#if loadError}<p role="status">Не удалось загрузить настройки. Используются начальные значения.</p>{/if}
</fieldset>

<style>
	.options { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3); border: 0; padding: 0; margin: var(--space-3) 0; }
	.options label { display: inline-flex; align-items: center; gap: var(--space-2); }
	.options a { color: var(--color-cta); }
	.options p { width: 100%; color: var(--color-error-text); margin: 0; }
</style>
