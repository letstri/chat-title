export interface Word { core: string; lead: string; trail: string; line: boolean; glued: boolean; source: number }
/**
 * A title for a chat from its first message and the text read off its images (by OCR, one string
 * an image), or "" when there are no words.
 */
export function title(text: string, images?: string[]): string;
/** How likely the title keeps each of `words(text, images)`, as a logit. */
export function scores(text: string, images?: string[]): number[];
/** The words the model reads: the message's first 96, then up to 64 from its images (source 1, 2, ...). */
export function words(text: string, images?: string[]): Word[];
export default title;
