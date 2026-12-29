<script lang="ts">
	import type { LiveHighlight, TimedSegment } from '$lib/services/live-highlights';

	let {
		highlights,
		activeInterval,
		canMark,
		segments,
		onpoint,
		oninterval,
		onlabel,
		onremove
	}: {
		highlights: LiveHighlight[];
		activeInterval: number | null;
		canMark: boolean;
		segments: TimedSegment[];
		onpoint: () => void;
		oninterval: () => void;
		onlabel: (index: number, label: string) => void;
		onremove: (index: number) => void;
	} = $props();

	function formatTime(seconds: number): string {
		const whole = Math.floor(seconds);
		return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
	}

	function nearbyText(mark: LiveHighlight): string | null {
		const matching = segments.filter((segment) => segment.start <= (mark.end ?? mark.start) && segment.end >= mark.start);
		return matching.length ? matching.map((segment) => segment.text).join(' ') : null;
	}
</script>

<section class="highlights" aria-labelledby="live-highlights-title">
	<div class="highlights-head">
		<h2 id="live-highlights-title">Важные моменты</h2>
		<div class="highlight-actions">
			<button class="btn btn-secondary" type="button" onclick={onpoint} disabled={!canMark || highlights.length >= 500} data-testid="live-mark-point">
				Отметить момент
			</button>
			<button class="btn btn-secondary" class:interval-active={activeInterval !== null} type="button" onclick={oninterval}
				disabled={!canMark || (highlights.length >= 500 && activeInterval === null)}
				aria-pressed={activeInterval !== null} data-testid="live-mark-interval">
				{activeInterval === null ? 'Начать важный интервал' : 'Завершить интервал'}
			</button>
		</div>
	</div>
	{#if activeInterval !== null}
		<p class="highlight-status" role="status">Идёт важный интервал{canMark ? '' : ' · запись на паузе'}</p>
	{:else if !canMark && highlights.length === 0}
		<p class="highlight-hint">Начните запись, чтобы отметить момент или интервал.</p>
	{/if}
	{#if highlights.length >= 500}
		<p class="highlight-hint" role="status">Достигнут предел: 500 отметок.</p>
	{/if}
	{#if highlights.length}
		<ul class="highlight-list">
			{#each highlights as mark, index}
				<li class="highlight-row">
					<div class="highlight-time">
						{formatTime(mark.start)}{index === activeInterval ? ' — сейчас' : mark.end !== null ? ` — ${formatTime(mark.end)}` : ''}
					</div>
					<div class="highlight-detail">
						<input class="input" type="text" maxlength="200" value={mark.label} aria-label={`Название отметки ${index + 1}`}
							placeholder="Название отметки" oninput={(event) => onlabel(index, event.currentTarget.value)} />
						{#if nearbyText(mark)}
							<p class="highlight-context">{nearbyText(mark)}</p>
						{/if}
					</div>
					<button class="btn btn-secondary" type="button" onclick={() => onremove(index)} aria-label={`Удалить отметку ${index + 1}`}>Удалить</button>
				</li>
			{/each}
		</ul>
	{/if}
</section>

<style>
	.highlights { display: flex; flex-direction: column; gap: var(--space-3); }
	.highlights-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
	.highlights h2 { margin: 0; font-size: 1rem; color: var(--color-text); }
	.highlight-actions { display: flex; flex-wrap: wrap; gap: var(--space-2); }
	.interval-active { background: var(--color-cta); color: var(--color-card); border-color: var(--color-cta); }
	.interval-active:hover:not(:disabled) { background: var(--color-cta-hover); }
	.highlight-status, .highlight-hint, .highlight-context { margin: 0; color: var(--color-muted); font-size: var(--text-small); }
	.highlight-status { color: var(--color-cta); font-weight: 600; }
	.highlight-list { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: var(--space-2); }
	.highlight-row { display: flex; align-items: flex-start; gap: var(--space-2); flex-wrap: wrap; }
	.highlight-time { color: var(--color-text); font-size: var(--text-small); padding: var(--space-2) 0; font-variant-numeric: tabular-nums; }
	.highlight-detail { flex: 1 1 12rem; min-width: 0; display: flex; flex-direction: column; gap: var(--space-2); }
	.highlight-context { overflow-wrap: anywhere; }
</style>
