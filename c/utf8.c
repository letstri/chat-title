#include "utf8.h"

#include <stdlib.h>
#include <string.h>

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) abort();
    return p;
}

size_t ct_utf8_decode(const char *s, uint32_t **out) {
    size_t cap = strlen(s) + 1, n = 0;
    uint32_t *cps = xmalloc(cap * sizeof(uint32_t));
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        unsigned char b = *p;
        uint32_t c, min;
        size_t need, k;
        if (b < 0x80) { cps[n++] = b; p++; continue; }
        else if ((b & 0xE0) == 0xC0) { c = b & 0x1F; need = 1; min = 0x80; }
        else if ((b & 0xF0) == 0xE0) { c = b & 0x0F; need = 2; min = 0x800; }
        else if ((b & 0xF8) == 0xF0) { c = b & 0x07; need = 3; min = 0x10000; }
        else { cps[n++] = 0xFFFD; p++; continue; }
        for (k = 1; k <= need; k++) {
            if ((p[k] & 0xC0) != 0x80) break;
            c = (c << 6) | (p[k] & 0x3F);
        }
        if (k <= need || c < min || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) {
            cps[n++] = 0xFFFD;
            p++;
            continue;
        }
        cps[n++] = c;
        p += k;
    }
    *out = cps;
    return n;
}

size_t ct_utf8_encode(const uint32_t *cps, size_t n, char **out) {
    char *buf = xmalloc(n * 4 + 1);
    size_t len = 0, i;
    for (i = 0; i < n; i++) {
        uint32_t c = cps[i];
        if (c < 0x80) {
            buf[len++] = (char)c;
        } else if (c < 0x800) {
            buf[len++] = (char)(0xC0 | (c >> 6));
            buf[len++] = (char)(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            buf[len++] = (char)(0xE0 | (c >> 12));
            buf[len++] = (char)(0x80 | ((c >> 6) & 0x3F));
            buf[len++] = (char)(0x80 | (c & 0x3F));
        } else {
            buf[len++] = (char)(0xF0 | (c >> 18));
            buf[len++] = (char)(0x80 | ((c >> 12) & 0x3F));
            buf[len++] = (char)(0x80 | ((c >> 6) & 0x3F));
            buf[len++] = (char)(0x80 | (c & 0x3F));
        }
    }
    buf[len] = '\0';
    *out = buf;
    return len;
}

size_t ct_utf8_count(const char *s) {
    uint32_t *cps;
    size_t n = ct_utf8_decode(s, &cps);
    free(cps);
    return n;
}

int ct_cp_in_literal(uint32_t c, const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        unsigned char b = *p;
        uint32_t v;
        if (b < 0x80) { v = b; p++; }
        else if ((b & 0xE0) == 0xC0) { v = b & 0x1F; p++; if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; } }
        else if ((b & 0xF0) == 0xE0) {
            v = b & 0x0F; p++;
            if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; }
            if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; }
        } else {
            v = b & 0x07; p++;
            if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; }
            if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; }
            if ((*p & 0xC0) == 0x80) { v = (v << 6) | (*p & 0x3F); p++; }
        }
        if (v == c) return 1;
    }
    return 0;
}
