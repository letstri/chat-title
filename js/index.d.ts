/** Settings for a title. */
export interface Options {
  /**
   * The most characters (Unicode code points) the title may have, spaces included; no limit by
   * default. The title is the best one that fits, never a cut word (in Chinese and Japanese, where
   * a character is a word, never a cut character), or "" when no word is that short. A fraction
   * acts as the whole number below it. A negative number or NaN throws a RangeError, and anything
   * but a number, or a setting that does not exist, a TypeError.
   */
  maxLength?: number | null;
  /**
   * The fewest characters the title should have, counted the same way; none by default. The title is
   * the best one at least that long. When there is none (a short message, or a lower `maxLength`,
   * which always wins), it is the longest one there is, so a minimum alone never gives "". Refused
   * like `maxLength` when it is not a length.
   */
  minLength?: number | null;
  /**
   * The names of what else came with the message. The first that fits `maxLength` is the title of a
   * message with no words and no text in its images. A lone string is one name.
   */
  files?: readonly string[] | string | null;
}
export interface Word { core: string; lead: string; trail: string; line: boolean; glued: boolean; source: number }
/** The text read off a chat's images, one string an image; a lone string is one image. */
export type Images = readonly string[] | string | null;
/**
 * A title for a chat from its first message and the text read off its images (by OCR, one string
 * an image), or "" when there are no words.
 */
export function title(text: string, images?: Images, options?: Options | null): string;
export function title(text: string, options: Options): string;
/** How likely the title keeps each of `words(text, images)`, as a logit. */
export function scores(text: string, images?: Images): number[];
/** The words the model reads: the message's first 96 without its SQL, then up to 64 from its images (source 1, 2, ...). */
export function words(text: string, images?: Images): Word[];
export default title;
