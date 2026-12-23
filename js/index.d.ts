export interface Word { core: string; lead: string; trail: string; line: boolean }
/** A title for a chat from its first message, or "" for a message with no words. */
export function title(text: string): string;
/** How likely the title keeps each word of `words(text)`, as a logit. */
export function scores(text: string): number[];
/** The words the model reads: the first 96, without the punctuation around them. */
export function words(text: string): Word[];
export default title;
