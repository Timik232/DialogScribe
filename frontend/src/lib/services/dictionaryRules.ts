export interface DictionaryTerm {
	term: string;
	aliases: string[];
}

export const MAX_TERMS = 300;
export const MAX_ALIASES = 10;
export const MAX_TERM_LENGTH = 100;

export function validateDictionary(terms: DictionaryTerm[]): string {
	if (terms.length > MAX_TERMS) return `Можно добавить не более ${MAX_TERMS} терминов.`;
	const seenTerms = new Map<string, string>();
	const seenAliases = new Map<string, string>();
	for (const [index, item] of terms.entries()) {
		const term = item.term.trim();
		if (!term || term.length > MAX_TERM_LENGTH) {
			return `Термин № ${index + 1}: укажите от 1 до ${MAX_TERM_LENGTH} символов.`;
		}
		const termKey = term.toLocaleLowerCase();
		if (seenTerms.has(termKey)) return `Термин «${term}» уже есть в словаре.`;
		seenTerms.set(termKey, term);
		if (item.aliases.length > MAX_ALIASES) return `Термин «${term}»: не более ${MAX_ALIASES} вариантов.`;
		const ownAliases = new Set<string>();
		for (const [aliasIndex, raw] of item.aliases.entries()) {
			const alias = raw.trim();
			if (!alias || alias.length > MAX_TERM_LENGTH) {
				return `Термин «${term}», вариант ${aliasIndex + 1}: укажите от 1 до ${MAX_TERM_LENGTH} символов.`;
			}
			const aliasKey = alias.toLocaleLowerCase();
			if (aliasKey === termKey) return `Термин «${term}»: вариант совпадает с самим термином.`;
			if (ownAliases.has(aliasKey)) return `Термин «${term}»: вариант «${alias}» повторяется.`;
			const otherTerm = seenAliases.get(aliasKey);
			if (otherTerm) return `Вариант «${alias}» уже указан для термина «${otherTerm}».`;
			ownAliases.add(aliasKey);
			seenAliases.set(aliasKey, term);
		}
	}
	return '';
}
