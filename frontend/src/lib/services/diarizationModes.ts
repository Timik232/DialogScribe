/** Both forms send these values as diarization_mode. The server maps simple and advanced to internal names. */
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
