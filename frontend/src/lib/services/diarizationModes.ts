/**
 * Режимы разметки транскрипта в выпадающем списке «Диаризация».
 *
 * `value` уходит на сервер как `diarization_mode` (REST /api/transcribe, jobs API и autoflow
 * переводят его через `routers/_helpers._map_diarization`), `label` — строка в <select>,
 * `hint` — пояснение под списком. Один источник для /transcribe и /autoflow, чтобы списки не разъезжались.
 *
 * `segments` — не диаризация: обычная транскрибация по фразам (границы даёт VAD/паузы),
 * у каждого сегмента свой start/end, спикеры не определяются. Понятное имя — «сегментация».
 */
export const DIARIZATION_MODES: ReadonlyArray<{ value: string; label: string; hint: string }> = [
	{ value: 'none', label: 'Нет', hint: 'Сплошной текст без меток времени.' },
	{
		value: 'segments',
		label: 'Сегментация (таймкоды фраз)',
		hint: 'Обычная транскрибация, разбитая на фразы по паузам: у каждой фразы время начала и конца. Говорящие не определяются.',
	},
	{
		value: 'simple',
		label: 'Простая',
		hint: 'Таймкоды фраз и определение говорящих, быстрый режим.',
	},
	{
		value: 'advanced',
		label: 'Расширенная',
		hint: 'Таймкоды фраз и определение говорящих, точный режим.',
	},
];

/** Пояснение выбранного режима; пустая строка для неизвестного значения. */
export function diarizationHint(mode: string): string {
	return DIARIZATION_MODES.find((m) => m.value === mode)?.hint ?? '';
}
