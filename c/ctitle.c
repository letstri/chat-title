/* ctitle: the command-line face of the C library, and the tool the Python test driver
 * (c/test_chat_title.py) runs. It reads one JSON request on stdin and writes one JSON reply on
 * stdout, so a shell one-liner works:
 *
 *   echo '{"text": "fix the build"}' | ./ctitle            -> {"title": "Fix the build"}
 *   echo '{"text": "fix the build", "max_length": 6}' | ./ctitle
 *   echo '{"text": "[Image #1]", "images": ["Billing\nPayment failed"]}' | ./ctitle
 *   echo '{"text": "fix the build", "want": "scores"}' | ./ctitle
 *
 * A request is {"text": "...", "images": ["..."], "max_length": N|null, "min_length": N|null,
 * "files": ["..."], "want": "title"|"scores"|"words"} (all but "text" optional; "want" defaults
 * to "title"). The reply is {"title": "..."} / {"scores": [...]} / {"words": [...]} /
 * {"error": "..."}. Strings are JSON with \u escapes for control characters, so any UTF-8
 * passes through. */
#include "chat_title.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void put_json_string(const char *s) {
    const unsigned char *p = (const unsigned char *)s;
    putchar('"');
    for (; *p; p++) {
        switch (*p) {
        case '"': fputs("\\\"", stdout); break;
        case '\\': fputs("\\\\", stdout); break;
        case '\n': fputs("\\n", stdout); break;
        case '\r': fputs("\\r", stdout); break;
        case '\t': fputs("\\t", stdout); break;
        default:
            if (*p < 0x20) printf("\\u%04x", *p);
            else putchar(*p);
        }
    }
    putchar('"');
}

/* --- a minimal JSON reader for the request ------------------------------------ */

typedef struct {
    const char *s;
    size_t i, n;
} J;

static void jskip(J *j) {
    while (j->i < j->n && (j->s[j->i] == ' ' || j->s[j->i] == '\n' || j->s[j->i] == '\r' || j->s[j->i] == '\t')) j->i++;
}

static int jpeek(J *j, char c) {
    jskip(j);
    return j->i < j->n && j->s[j->i] == c;
}

static int jeat(J *j, char c) {
    if (jpeek(j, c)) { j->i++; return 1; }
    return 0;
}

static void jfail(void) {
    fputs("{\"error\": \"bad request\"}\n", stdout);
    exit(2);
}

static int jhex(const char *p) {
    int v = 0, k;
    for (k = 0; k < 4; k++) {
        char c = p[k];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= c - '0';
        else if (c >= 'a' && c <= 'f') v |= c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') v |= c - 'A' + 10;
        else jfail();
    }
    return v;
}

static void put_utf8(char **out, size_t *len, size_t *cap, unsigned c) {
    if (*len + 5 > *cap) {
        *cap = *cap ? *cap * 2 : 64;
        *out = realloc(*out, *cap);
        if (!*out) abort();
    }
    if (c < 0x80) (*out)[(*len)++] = (char)c;
    else if (c < 0x800) {
        (*out)[(*len)++] = (char)(0xC0 | (c >> 6));
        (*out)[(*len)++] = (char)(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        (*out)[(*len)++] = (char)(0xE0 | (c >> 12));
        (*out)[(*len)++] = (char)(0x80 | ((c >> 6) & 0x3F));
        (*out)[(*len)++] = (char)(0x80 | (c & 0x3F));
    } else {
        (*out)[(*len)++] = (char)(0xF0 | (c >> 18));
        (*out)[(*len)++] = (char)(0x80 | ((c >> 12) & 0x3F));
        (*out)[(*len)++] = (char)(0x80 | ((c >> 6) & 0x3F));
        (*out)[(*len)++] = (char)(0x80 | (c & 0x3F));
    }
}

static char *jstring(J *j) {
    char *out = NULL;
    size_t len = 0, cap = 0;
    jskip(j);
    if (j->i >= j->n || j->s[j->i] != '"') jfail();
    j->i++;
    while (j->i < j->n && j->s[j->i] != '"') {
        unsigned char c = (unsigned char)j->s[j->i++];
        if (c == '\\') {
            char e = j->s[j->i++];
            unsigned cp;
            if (e == 'n') cp = '\n';
            else if (e == 'r') cp = '\r';
            else if (e == 't') cp = '\t';
            else if (e == 'b') cp = '\b';
            else if (e == 'f') cp = '\f';
            else if (e == '"') cp = '"';
            else if (e == '\\') cp = '\\';
            else if (e == '/') cp = '/';
            else if (e == 'u') {
                cp = (unsigned)jhex(j->s + j->i);
                j->i += 4;
                if (cp >= 0xD800 && cp <= 0xDBFF && j->i + 6 <= j->n && j->s[j->i] == '\\' && j->s[j->i + 1] == 'u') {
                    unsigned lo = (unsigned)jhex(j->s + j->i + 2);
                    if (lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        j->i += 6;
                    }
                }
            } else jfail();
            put_utf8(&out, &len, &cap, cp);
        } else {
            put_utf8(&out, &len, &cap, c);
        }
    }
    if (j->i >= j->n) jfail();
    j->i++;
    if (!out) { out = malloc(1); if (!out) abort(); }
    out[len] = '\0';
    return out;
}

static char **jstrings(J *j, size_t *n_out) {
    char **v = NULL;
    size_t n = 0, cap = 0;
    if (!jeat(j, '[')) jfail();
    if (jpeek(j, ']')) { j->i++; *n_out = 0; return v; }
    for (;;) {
        char *s = jstring(j);
        if (n == cap) { cap = cap ? cap * 2 : 4; v = realloc(v, cap * sizeof(char *)); if (!v) abort(); }
        v[n++] = s;
        if (jeat(j, ',')) continue;
        if (jeat(j, ']')) break;
        jfail();
    }
    *n_out = n;
    return v;
}

static int jlong(J *j, int *has) {
    int neg = 0;
    long v = 0;
    jskip(j);
    if (j->i + 4 <= j->n && strncmp(j->s + j->i, "null", 4) == 0) { j->i += 4; *has = 0; return 0; }
    if (j->i < j->n && j->s[j->i] == '-') { neg = 1; j->i++; }
    if (j->i >= j->n || j->s[j->i] < '0' || j->s[j->i] > '9') jfail();
    while (j->i < j->n && j->s[j->i] >= '0' && j->s[j->i] <= '9') v = v * 10 + (j->s[j->i++] - '0');
    if (j->i < j->n && (j->s[j->i] == '.' || j->s[j->i] == 'e' || j->s[j->i] == 'E')) jfail();
    *has = 1;
    return (int)(neg ? -v : v);
}

int main(void) {
    size_t cap = 1 << 16, n = 0, r;
    char *buf = malloc(cap);
    J j;
    char *text = NULL, *want = NULL;
    char **images = NULL, **files = NULL;
    size_t n_images = 0, n_files = 0;
    int has_max = 0, has_min = 0, max_length = 0, min_length = 0;
    chat_title_options opt;
    if (!buf) return 1;
    while ((r = fread(buf + n, 1, cap - n, stdin)) > 0) {
        n += r;
        if (n == cap) { cap *= 2; buf = realloc(buf, cap); if (!buf) abort(); }
    }
    buf[n] = '\0';
    j.s = buf;
    j.i = 0;
    j.n = n;
    if (!jeat(&j, '{')) jfail();
    while (!jpeek(&j, '}')) {
        char *key = jstring(&j);
        if (!jeat(&j, ':')) jfail();
        if (strcmp(key, "text") == 0) text = jstring(&j);
        else if (strcmp(key, "want") == 0) want = jstring(&j);
        else if (strcmp(key, "images") == 0) images = jstrings(&j, &n_images);
        else if (strcmp(key, "files") == 0) files = jstrings(&j, &n_files);
        else if (strcmp(key, "max_length") == 0) max_length = jlong(&j, &has_max);
        else if (strcmp(key, "min_length") == 0) min_length = jlong(&j, &has_min);
        else jfail();
        free(key);
        if (jeat(&j, ',')) continue;
        break;
    }
    if (!jeat(&j, '}')) jfail();
    if (!text) text = calloc(1, 1);
    if (!want) want = calloc(1, 1);
    if (strcmp(want, "scores") == 0) {
        float *sc;
        size_t m, i;
        if (chat_title_scores(text, (const char *const *)images, n_images, &sc, &m) != 0) jfail();
        fputs("{\"scores\": [", stdout);
        for (i = 0; i < m; i++) printf("%s%.6f", i ? ", " : "", (double)sc[i]);
        fputs("]}\n", stdout);
        chat_title_free(sc);
    } else if (strcmp(want, "words") == 0) {
        chat_title_word *ws;
        size_t m, i;
        if (chat_title_words(text, (const char *const *)images, n_images, &ws, &m) != 0) jfail();
        fputs("{\"words\": [", stdout);
        for (i = 0; i < m; i++) {
            printf("%s{\"core\": ", i ? ", " : "");
            put_json_string(ws[i].core);
            fputs(", \"lead\": ", stdout);
            put_json_string(ws[i].lead);
            fputs(", \"trail\": ", stdout);
            put_json_string(ws[i].trail);
            printf(", \"line\": %s, \"glued\": %s, \"source\": %lu}", ws[i].line ? "true" : "false", ws[i].glued ? "true" : "false", (unsigned long)ws[i].source);
        }
        fputs("]}\n", stdout);
        chat_title_words_free(ws, m);
    } else {
        char *t;
        opt = chat_title_default_options();
        opt.has_max_length = has_max;
        opt.max_length = max_length;
        opt.has_min_length = has_min;
        opt.min_length = min_length;
        opt.files = (const char *const *)files;
        opt.n_files = n_files;
        t = chat_title(text, (const char *const *)images, n_images, &opt);
        if (!t) { fputs("{\"error\": \"bad length\"}\n", stdout); return 3; }
        fputs("{\"title\": ", stdout);
        put_json_string(t);
        fputs("}\n", stdout);
        chat_title_free(t);
    }
    return 0;
}
