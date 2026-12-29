import { fetchApi } from '$lib/services/api';
import type { DictionaryTerm } from '$lib/services/dictionaryRules';

export interface TranscriptSettings {
	clean_fillers: boolean;
	use_dictionary: boolean;
	terms: DictionaryTerm[];
}

export function loadTranscriptSettings(): Promise<TranscriptSettings> {
	return fetchApi('GET', '/api/settings/transcript');
}

export function saveTranscriptSettings(settings: TranscriptSettings): Promise<TranscriptSettings> {
	return fetchApi('PUT', '/api/settings/transcript', {
		headers: { 'Content-Type': 'application/json' },
		body: JSON.stringify(settings)
	});
}
