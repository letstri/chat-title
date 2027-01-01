#ifndef CT_UTF8_H
#define CT_UTF8_H
#include <stddef.h>
#include <stdint.h>

/* Decodes UTF-8 into code points. Every invalid byte becomes U+FFFD (the replacement character),
 * so the result is always valid and never fails. `*out` is malloc'd; the caller frees it.
 * Returns the number of code points. */
size_t ct_utf8_decode(const char *s, uint32_t **out);

/* Encodes code points as UTF-8. `*out` is malloc'd and NUL-terminated; the caller frees it.
 * Returns the byte length (not counting the NUL). */
size_t ct_utf8_encode(const uint32_t *cps, size_t n, char **out);

/* Code points in a UTF-8 string, counting each invalid byte as one (U+FFFD). */
size_t ct_utf8_count(const char *s);

/* Whether code point `c` is in the UTF-8 literal `s` (a short list such as "/._@:#"). */
int ct_cp_in_literal(uint32_t c, const char *s);

#endif
