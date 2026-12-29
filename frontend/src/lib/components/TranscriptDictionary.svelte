<script lang="ts">
	import { onMount, tick } from 'svelte';
	import TranscriptPreview from './TranscriptPreview.svelte';
	import {
		loadTranscriptSettings,
		saveTranscriptSettings,
		type TranscriptSettings
	} from '$lib/services/transcriptSettings';
	import {
		validateDictionary,
		MAX_ALIASES,
		MAX_TERMS,
		type DictionaryTerm
	} from '$lib/services/dictionaryRules';

	const defaults = (): TranscriptSettings => ({ clean_fillers: false, use_dictionary: true, terms: [] });

	let settings: TranscriptSettings = $state(defaults());
	let loaded = $state(false);
	let loading = $state(false);
	let saving = $state(false);
	let loadError = $state('');
	let saveError = $state('');
	let notice = $state('');
	let search = $state('');
	let termsList: HTMLUListElement | undefined = $state();

	async function addTerm(): Promise<void> {
		settings.terms.push({ term: '', aliases: [] });
		search = '';
		edited();
		await tick();
		const inputs = termsList?.querySelectorAll<HTMLInputElement>('.term > .field input');
		inputs?.[inputs.length - 1]?.focus();
	}

	async function load(): Promise<void> {
		loading = true;
		loadError = '';
		try {
			settings = await loadTranscriptSettings();
			loaded = true;
		} catch (e) {
			loadError = e instanceof Error ? e.message : 'Не удалось загрузить настройки.';
		} finally {
			loading = false;
		}
	}

	function matches(term: DictionaryTerm): boolean {
		const query = search.trim().toLocaleLowerCase();
		return !query || [term.term, ...term.aliases].some((value) => value.toLocaleLowerCase().includes(query));
	}

	function edited(): void {
		notice = '';
		saveError = '';
	}

	async function save(): Promise<void> {
		if (saving) return;
		notice = '';
		const invalid = validateDictionary(settings.terms);
		if (invalid) {
			saveError = invalid;
			return;
		}
		saving = true;
		saveError = '';
		const payload: TranscriptSettings = {
			clean_fillers: settings.clean_fillers,
			use_dictionary: settings.use_dictionary,
			terms: settings.terms.map(({ term, aliases }) => ({
				term: term.trim(),
				aliases: aliases.map((alias) => alias.trim()).filter(Boolean)
			}))
		};
		try {
			await saveTranscriptSettings(payload);
			notice = 'Настройки сохранены.';
		} catch (e) {
			saveError = e instanceof Error ? e.message : 'Не удалось сохранить настройки.';
		} finally {
			saving = false;
		}
	}

	onMount(() => {
		void load();
	});
</script>

<section id="transcript-settings" class="dictionary" aria-labelledby="transcript-settings-title">
	<h2 id="transcript-settings-title">Обработка транскрипции</h2>
	{#if !loaded}
		{#if loading}
			<p class="muted">Загрузка настроек...</p>
		{:else}
			<p class="error-banner" role="alert">Не удалось загрузить настройки: {loadError}</p>
			<button class="btn btn-secondary" type="button" onclick={load}>Повторить</button>
		{/if}
	{:else}
		<div class="options">
			<label class="option"><input type="checkbox" bind:checked={settings.clean_fillers} onchange={edited} /> Удалять слова-паразиты по умолчанию</label>
			<label class="option"><input type="checkbox" bind:checked={settings.use_dictionary} onchange={edited} /> Применять личный словарь по умолчанию</label>
		</div>

		<h3>Личный словарь</h3>
		<label class="field">Поиск по словарю
			<input class="input" type="search" bind:value={search} />
		</label>
		<ul class="terms" bind:this={termsList}>
			{#each settings.terms.filter(matches) as item (item)}
				<li class="term">
					<label class="field">Правильное написание
						<input class="input" bind:value={item.term} oninput={edited} maxlength="100" />
					</label>
					<ul class="aliases">
						{#each item.aliases as _, aliasIndex (aliasIndex)}
							<li class="alias">
								<label class="field">Вариант распознавания
									<input class="input" bind:value={item.aliases[aliasIndex]} oninput={edited} maxlength="100" />
								</label>
								<button class="btn btn-secondary" type="button" onclick={() => { item.aliases.splice(aliasIndex, 1); edited(); }}>Удалить вариант</button>
							</li>
						{/each}
					</ul>
					<div class="actions">
						<button class="btn btn-secondary" type="button" disabled={item.aliases.length >= MAX_ALIASES} onclick={() => { item.aliases.push(''); edited(); }}>Добавить вариант</button>
						<button class="btn btn-secondary" type="button" onclick={() => { settings.terms.splice(settings.terms.indexOf(item), 1); edited(); }}>Удалить термин</button>
					</div>
				</li>
			{:else}
				<li class="empty">{search.trim() ? 'Ничего не найдено.' : 'Словарь пуст. Добавьте термин, который распознаётся неправильно.'}</li>
			{/each}
		</ul>

		<div class="actions">
			<button class="btn btn-secondary" type="button" disabled={settings.terms.length >= MAX_TERMS} onclick={addTerm}>Добавить термин</button>
			<button class="btn btn-primary" type="button" disabled={saving} onclick={save}>{saving ? 'Сохранение...' : 'Сохранить настройки'}</button>
			<span class="muted">{settings.terms.length} / {MAX_TERMS} терминов</span>
		</div>
		{#if saveError}<p class="error-banner" role="alert">{saveError}</p>{/if}
		{#if notice}<p role="status">{notice}</p>{/if}

		<TranscriptPreview cleanFillers={settings.clean_fillers} useDictionary={settings.use_dictionary} />
	{/if}
</section>

<style>
	.dictionary {
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
	}
	.dictionary h2,
	.dictionary h3,
	.dictionary p,
	.dictionary ul {
		margin: 0;
	}
	.dictionary h3 {
		margin-top: var(--space-3);
	}
	.options {
		display: flex;
		flex-wrap: wrap;
		gap: var(--space-3);
	}
	.option {
		display: inline-flex;
		align-items: center;
		gap: var(--space-2);
		font-size: var(--text-small);
	}
	.field {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
		font-size: var(--text-small);
		color: var(--color-muted);
		min-width: 0;
	}
	.terms,
	.aliases {
		list-style: none;
		padding: 0;
	}
	.term {
		display: flex;
		flex-direction: column;
		gap: var(--space-3);
		padding: var(--space-3) 0;
		border-top: 1px solid var(--color-border);
	}
	.aliases {
		display: flex;
		flex-direction: column;
		gap: var(--space-2);
	}
	.alias,
	.actions {
		display: flex;
		align-items: flex-end;
		gap: var(--space-2);
		flex-wrap: wrap;
	}
	.alias .field {
		flex: 1;
		min-width: 12rem;
	}
	.empty {
		padding: var(--space-3) 0;
		border-top: 1px solid var(--color-border);
		color: var(--color-muted);
		font-size: var(--text-small);
	}
	.muted {
		color: var(--color-muted);
		font-size: var(--text-small);
	}
</style>
