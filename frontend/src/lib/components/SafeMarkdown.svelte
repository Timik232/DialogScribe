<script lang="ts">
	import { renderMarkdownSafe } from '$lib/services/safeHtml';

	let {
		markdown = '',
		breaks = true,
		class: cls = undefined
	}: { markdown?: string; breaks?: boolean; class?: string } = $props();

	// Only pass sanitized Markdown to {@html}; never render raw model output.
	let html = $derived(markdown ? renderMarkdownSafe(markdown, { breaks }) : '');
</script>

{#if html}
	<div class={cls}>{@html html}</div>
{/if}
