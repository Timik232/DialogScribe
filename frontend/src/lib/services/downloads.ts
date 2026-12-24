import { fetchApiBlob } from '$lib/services/api';

export function downloadBlob(blob: Blob, filename: string): void {
	const url = URL.createObjectURL(blob);
	const link = document.createElement('a');
	link.href = url;
	link.download = filename;
	document.body.appendChild(link);
	try {
		link.click();
	} finally {
		link.remove();
		// Give the browser time to consume the URL after the click.
		window.setTimeout(() => URL.revokeObjectURL(url), 1000);
	}
}

export async function downloadSummary(
	markdown: string,
	format: 'txt' | 'docx' | 'pdf',
	filename: string
): Promise<void> {
	const blob = await fetchApiBlob('POST', '/api/export', {
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify({ data: { text: markdown }, kind: 'summary', format, filename })
	});
	downloadBlob(blob, `${filename}.${format}`);
}
