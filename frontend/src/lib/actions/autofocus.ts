// Focuses the element on mount; stands in for the `autofocus` attribute that Svelte's a11y rule rejects.
export function autofocus(node: HTMLElement): void {
	node.focus();
}
