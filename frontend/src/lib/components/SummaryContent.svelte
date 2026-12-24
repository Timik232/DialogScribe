<script lang="ts">
	import SafeMarkdown from '$lib/components/SafeMarkdown.svelte';

	let { markdown }: { markdown: string } = $props();
</script>

<div class="summary-content">
	<SafeMarkdown {markdown} />
</div>

<style>
	.summary-content {
		min-width: 0;
		padding: clamp(0.75rem, 3vw, 1.25rem);
		background-color: var(--color-bg);
		border-radius: var(--radius-sm);
		color: var(--color-text);
		font-size: 0.9375rem;
		line-height: 1.7;
		overflow-wrap: anywhere;
	}

	.summary-content :global {
		h1, h2, h3, h4, h5, h6 {
			margin: 1.25em 0 0.5em;
			line-height: 1.3;
		}

		p, ul, ol, blockquote, pre, table {
			margin: 0 0 0.75em;
		}

		ul, ol {
			padding-inline-start: 1.5em;
		}

		li + li {
			margin-block-start: 0.25em;
		}

		pre {
			white-space: pre-wrap;
		}

		a {
			color: var(--color-primary);
			text-decoration: underline;
			text-underline-offset: 0.15em;
		}

		table {
			width: 100%;
			table-layout: fixed;
			border-collapse: collapse;
		}

		th, td {
			padding: 0.375rem 0.5rem;
			border: 1px solid var(--color-border);
			text-align: start;
			vertical-align: top;
		}

		img {
			max-width: 100%;
			height: auto;
		}
	}

	.summary-content > :global(div > :first-child) {
		margin-block-start: 0;
	}

	.summary-content > :global(div > :last-child) {
		margin-block-end: 0;
	}
</style>
