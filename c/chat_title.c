/* chat-title: names a chat from its first message, in any language and from the text in its
 * screenshots. Mirrors SPEC.md and python/chat_title/ (the reference); the model is compiled in
 * (c/title_bin.c). C99, no dependencies but libm. */
#include "chat_title.h"
#include "sql.h"
#include "title_bin.h"
#include "utf8.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* --- constants from SPEC.md ---------------------------------------------------- */

static const char STRIP[] = ".,:;!?()[]{}\"'«»“”‘’*`<>";

#define OFF_PRE 4096u
#define OFF_SUF 5120u
#define OFF_SHAPE 6144u
#define OFF_LEN 6208u
#define OFF_POS 6215u
#define OFF_LEAD 6225u
#define OFF_TRAIL 6234u
#define OFF_LINE 6243u
#define OFF_SENT 6245u
#define OFF_GLUE 6249u
#define OFF_SOURCE 6251u
#define OFF_SAYS 6253u
#define OFF_LIMIT 6260u
#define ROOMY 60

/* Words a title may not leave out: without them it says the opposite. */
static const char NEGATIONS[] =
    "no not never without cannot nor none не ні без ніколи немає нема нет ни никогда нельзя nie bez nigdy není nikdy nicht kein keine keinen ohne niet geen zonder nooit pas sans jamais ne sin nunca não sem non senza mai nu fără nem nélkül inte utan aldrig ei ilman δεν χωρίς değil olmadan لا لم ليس بدون לא בלי نه नहीं बिना না نہیں không ไม่ tidak tanpa bukan hindi hakuna bila";
/* How keys and tokens start, in small letters. */
static const char *const KEYS[] = {"sk-", "sk_", "pk_", "rk_", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "glpat-", "xox", "akia", "asia", "eyj", "aiza", "npm_", "whsec_", "hf_", NULL};
static const char *const PASSWORDS[] = {"password", "passwd", "pwd", "пароль", NULL};
static const char *const SECRETS[] = {"password", "passwd", "pwd", "пароль", "secret", "token", "apikey", "api_key", "api-key", "access_key", NULL};

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) abort();
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) abort();
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = xmalloc(n);
    memcpy(p, s, n);
    return p;
}

static char *enc(const uint32_t *c, size_t n) {
    char *out;
    ct_utf8_encode(c, n, &out);
    return out;
}

/* --- the model ----------------------------------------------------------------- */

typedef struct {
    float *in_w, *in_b, *back_w, *back_b, *a_f, *a_b, *mix_w, *mix_b;
} Scan;

typedef struct {
    int d, layers;
    size_t max_tokens, max_image_tokens, max_cost, max_skip, rows;
    /* Unicode tables from the binary. */
    uint32_t *lower_from, *lower_to;
    size_t n_lower;
    uint32_t *upper_from, *upper_to;
    size_t n_upper;
    uint32_t *punct_lo, *punct_hi;
    size_t n_punct;
    uint32_t *solo_lo, *solo_hi;
    size_t n_solo;
    float *emb;
    Scan *scans;
    float *out_w, *out_b;
} Model;

static Model *g_model = NULL;

static uint32_t u32_at(const unsigned char *b, size_t at) {
    return (uint32_t)b[at] | ((uint32_t)b[at + 1] << 8) | ((uint32_t)b[at + 2] << 16) | ((uint32_t)b[at + 3] << 24);
}

static float f32_at(const unsigned char *b, size_t at) {
    uint32_t u = u32_at(b, at);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static int within(const uint32_t *lo, const uint32_t *hi, size_t n, uint32_t c) {
    /* Sorted inclusive ranges: the last range whose start <= c. */
    size_t a = 0, b = n;
    if (n == 0) return 0;
    while (a < b) {
        size_t m = a + (b - a) / 2;
        if (lo[m] <= c) a = m + 1;
        else b = m;
    }
    return a > 0 && c <= hi[a - 1];
}

/* Reads the header, the Unicode tables, then each tensor's int8 values times its scale. */
static const Model *model(void) {
    const unsigned char *bin = chat_title_bin;
    Model *m;
    size_t at, i, n, heads, data;
    uint32_t counts[4];
    int layer, k;
    if (g_model) return g_model;
    if (chat_title_bin_len < 56 || memcmp(bin, "CTTL", 4) != 0 || u32_at(bin, 4) != 4) abort();
    m = xcalloc(1, sizeof(Model));
    m->d = (int)u32_at(bin, 8);
    m->layers = (int)u32_at(bin, 12);
    m->rows = (size_t)u32_at(bin, 16);
    m->max_tokens = (size_t)u32_at(bin, 20);
    m->max_image_tokens = (size_t)u32_at(bin, 24);
    m->max_cost = (size_t)u32_at(bin, 28);
    m->max_skip = (size_t)u32_at(bin, 32);
    n = (size_t)u32_at(bin, 36);
    for (i = 0; i < 4; i++) counts[i] = u32_at(bin, 40 + 4 * i);
    at = 56;
#define READ_PAIRS(count, from, to, cnt) \
    do { \
        size_t q; \
        (cnt) = (count); \
        (from) = xmalloc(((cnt) + 1) * sizeof(uint32_t)); \
        (to) = xmalloc(((cnt) + 1) * sizeof(uint32_t)); \
        for (q = 0; q < (cnt); q++, at += 8) { \
            (from)[q] = u32_at(bin, at); \
            (to)[q] = u32_at(bin, at + 4); \
        } \
    } while (0)
    READ_PAIRS(counts[0], m->lower_from, m->lower_to, m->n_lower);
    READ_PAIRS(counts[1], m->upper_from, m->upper_to, m->n_upper);
    READ_PAIRS(counts[2], m->punct_lo, m->punct_hi, m->n_punct);
    READ_PAIRS(counts[3], m->solo_lo, m->solo_hi, m->n_solo);
#undef READ_PAIRS
    heads = at;
    data = heads + 8 * n;
    {
        size_t *lens = xmalloc((n + 1) * sizeof(size_t));
        float *scales = xmalloc((n + 1) * sizeof(float));
        float **tensors = xmalloc((n + 1) * sizeof(float *));
        for (i = 0; i < n; i++) {
            size_t j;
            lens[i] = (size_t)u32_at(bin, heads + 8 * i);
            scales[i] = f32_at(bin, heads + 8 * i + 4);
            tensors[i] = xmalloc((lens[i] + 1) * sizeof(float));
            for (j = 0; j < lens[i]; j++) {
                int8_t v = (int8_t)bin[data + j];
                tensors[i][j] = (float)v * scales[i];
            }
            data += lens[i];
        }
        m->emb = tensors[0];
        m->scans = xcalloc((size_t)m->layers, sizeof(Scan));
        {
            size_t ti = 1;
            for (layer = 0; layer < m->layers; layer++) {
                Scan *s = &m->scans[layer];
                s->in_w = tensors[ti++];
                s->in_b = tensors[ti++];
                s->back_w = tensors[ti++];
                s->back_b = tensors[ti++];
                s->a_f = tensors[ti++];
                s->a_b = tensors[ti++];
                s->mix_w = tensors[ti++];
                s->mix_b = tensors[ti++];
                for (k = 0; k < m->d; k++) {
                    s->a_f[k] = sigmoid(s->a_f[k]);
                    s->a_b[k] = sigmoid(s->a_b[k]);
                }
            }
            m->out_w = tensors[ti++];
            m->out_b = tensors[ti++];
        }
        free(lens);
        free(scales);
        free(tensors);
    }
    g_model = m;
    return m;
}

static int has_lower(const Model *m, uint32_t c) {
    size_t a = 0, b = m->n_lower;
    while (a < b) {
        size_t mid = a + (b - a) / 2;
        if (m->lower_from[mid] < c) a = mid + 1;
        else b = mid;
    }
    return a < m->n_lower && m->lower_from[a] == c;
}

static uint32_t lower_of(const Model *m, uint32_t c) {
    size_t a = 0, b = m->n_lower;
    while (a < b) {
        size_t mid = a + (b - a) / 2;
        if (m->lower_from[mid] < c) a = mid + 1;
        else b = mid;
    }
    if (a < m->n_lower && m->lower_from[a] == c) return m->lower_to[a];
    return c;
}

static int has_upper(const Model *m, uint32_t c) {
    size_t a = 0, b = m->n_upper;
    while (a < b) {
        size_t mid = a + (b - a) / 2;
        if (m->upper_from[mid] < c) a = mid + 1;
        else b = mid;
    }
    return a < m->n_upper && m->upper_from[a] == c;
}

static int upper_of(const Model *m, uint32_t c, uint32_t *out) {
    size_t a = 0, b = m->n_upper;
    while (a < b) {
        size_t mid = a + (b - a) / 2;
        if (m->upper_from[mid] < c) a = mid + 1;
        else b = mid;
    }
    if (a < m->n_upper && m->upper_from[a] == c) {
        *out = m->upper_to[a];
        return 1;
    }
    return 0;
}

static int is_solo(const Model *m, uint32_t c) {
    return within(m->solo_lo, m->solo_hi, m->n_solo, c);
}

/* Whitespace, and the control and format characters (zero-width spaces, bidi controls, a
 * byte-order mark) that must not end up in a title. */
static int blank(uint32_t c) {
    return (c <= 32) || c == 0x7F || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200F) ||
           (c >= 0x2028 && c <= 0x202E) || c == 0x202F || c == 0x205F || (c >= 0x2060 && c <= 0x2064) ||
           (c >= 0x2066 && c <= 0x2069) || c == 0x3000 || c == 0xFEFF;
}

static int stripped(const Model *m, uint32_t c) {
    if (c < 128) {
        if (c == 0) return 0;
        return strchr(STRIP, (int)c) != NULL;
    }
    if (ct_cp_in_literal(c, STRIP)) return 1;
    return within(m->punct_lo, m->punct_hi, m->n_punct, c);
}

static uint32_t mark(uint32_t c) {
    switch (c) {
    case ',': case 0xFF0C: case 0x3001: case 0x60C: return 1;
    case '.': case 0x3002: case 0x964: case 0x6D4: case 0xFF61: return 2;
    case ':': case 0xFF1A: return 3;
    case ';': case 0xFF1B: case 0x61B: return 4;
    case '?': case 0xFF1F: case 0x61F: return 5;
    case '!': case 0xFF01: return 6;
    case ')': case 0xFF09: return 7;
    default: return 8;
    }
}

/* --- words ---------------------------------------------------------------------- */

typedef struct {
    char *core, *lead, *trail;
    int line, glued;
    size_t source;
} Word;

typedef struct {
    Word *v;
    size_t n, cap;
} Words;

static void words_push(Words *w, Word x) {
    if (w->n == w->cap) {
        w->cap = w->cap ? w->cap * 2 : 16;
        w->v = realloc(w->v, w->cap * sizeof(Word));
        if (!w->v) abort();
    }
    w->v[w->n++] = x;
}

/* Appends text to a malloc'd NUL-terminated string. */
static void str_append(char **s, const char *add) {
    size_t a = strlen(*s), b = strlen(add);
    char *p = realloc(*s, a + b + 1);
    if (!p) abort();
    memcpy(p + a, add, b + 1);
    *s = p;
}

/* Words of one text: a chunk between blanks loses the punctuation on its ends; a character of a
 * solo script is a word of its own; a word is glued when no blank comes before it. */
static void tokens(const Model *m, const char *text, size_t limit, size_t source, Words *out) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(text, &cs);
    size_t i = 0, first_count = out->n;
    int line = 1;
    (void)first_count;
    while (i < n && out->n - first_count < limit) {
        size_t j, a, z;
        if (blank(cs[i])) {
            if (cs[i] == 10) line = 1;
            i++;
            continue;
        }
        j = i;
        while (j < n && !blank(cs[j])) j++;
        a = i;
        z = j;
        while (a < z && stripped(m, cs[a])) a++;
        while (z > a && stripped(m, cs[z - 1])) z--;
        if (a < z) {
            size_t first = out->n, k = a;
            while (k < z && out->n - first_count < limit) {
                size_t e, pa, pz;
                char *core, *lead, *trail;
                if (is_solo(m, cs[k])) e = k + 1;
                else {
                    e = k;
                    while (e < z && !is_solo(m, cs[e])) e++;
                }
                pa = k;
                pz = e;
                while (pa < pz && stripped(m, cs[pa])) pa++;
                while (pz > pa && stripped(m, cs[pz - 1])) pz--;
                if (pa == pz) {
                    /* Only punctuation between solo characters: it trails the word before. */
                    char *piece = enc(cs + k, e - k);
                    str_append(&out->v[out->n - 1].trail, piece);
                    free(piece);
                } else {
                    Word w;
                    int glued = out->n > first;
                    core = enc(cs + pa, pz - pa);
                    lead = enc(cs + k, pa - k);
                    trail = enc(cs + pz, e - pz);
                    w.core = core;
                    w.lead = lead;
                    w.trail = trail;
                    w.line = line && !glued;
                    w.glued = glued;
                    w.source = source;
                    words_push(out, w);
                }
                k = e;
            }
            {
                char *pre = enc(cs + i, a - i);
                str_append(&out->v[first].lead, pre);
                free(pre);
            }
            {
                char *post = enc(cs + z, j - z);
                str_append(&out->v[out->n - 1].trail, post);
                free(post);
            }
            line = 0;
        }
        i = j;
    }
    free(cs);
}

/* The words the model reads: the message's first MAX_TOKENS (source 0), then those of each
 * image's text in turn (source 1, 2, ...) up to MAX_IMAGE_TOKENS in all. */
static Words read_words(const Model *m, const char *message, const char *const *images, size_t n_images) {
    Words out = {NULL, 0, 0};
    size_t room = m->max_image_tokens, k;
    tokens(m, message, m->max_tokens, 0, &out);
    for (k = 0; k < n_images; k++) {
        size_t before = out.n;
        tokens(m, images[k], room, k + 1, &out);
        room -= out.n - before;
    }
    return out;
}

static uint32_t fnv(const uint32_t *cps, size_t n, uint32_t seed) {
    uint32_t h = 2166136261u ^ seed;
    size_t i;
    for (i = 0; i < n; i++) h = (h ^ cps[i]) * 16777619u;
    return h;
}

static size_t bucket(size_t x, const size_t *edges, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) if (x < edges[i]) return i;
    return n;
}

static size_t punct_class(const char *s, int last) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(s, &cs);
    size_t r = 0;
    if (n) r = mark(last ? cs[n - 1] : cs[0]);
    free(cs);
    return r;
}

/* Whether a word only stands for an attachment: `Image` or `#3` in "[Image #3]". */
static int marker(const char *core) {
    const unsigned char *p;
    if (strcmp(core, "Image") == 0) return 1;
    if (core[0] != '#' || core[1] == '\0') return 0;
    for (p = (const unsigned char *)core + 1; *p; p++) if (*p < '0' || *p > '9') return 0;
    return 1;
}

/* How many words the message has that are not attachment markers. */
static size_t says(const Words *ws) {
    size_t i, c = 0;
    for (i = 0; i < ws->n; i++) if (ws->v[i].source == 0 && !marker(ws->v[i].core)) c++;
    return c;
}

/* --- features ------------------------------------------------------------------- */

/* Row indices of the feature table for each word. */
static uint32_t *features(const Model *m, const Words *ws, long max_length) {
    static const size_t says_edges[] = {1, 2, 3, 4, 6, 9};
    static const size_t limit_edges[] = {16, 21, 26, 32, 40, ROOMY};
    static const size_t len_edges[] = {2, 3, 4, 6, 9, 13};
    static const size_t pos_edges[] = {1, 2, 3, 4, 6, 9, 13, 21, 36};
    uint32_t said = (uint32_t)(OFF_SAYS + bucket(says(ws), says_edges, 6));
    uint32_t limit = (uint32_t)(OFF_LIMIT + (max_length < 0 ? 6 : bucket((size_t)max_length, limit_edges, 6)));
    uint32_t *rows = xmalloc((ws->n * 14 + 1) * sizeof(uint32_t));
    size_t i, sent = 0, pos = 0, source = 0;
    for (i = 0; i < ws->n; i++) {
        const Word *w = &ws->v[i];
        uint32_t *row = rows + i * 14;
        uint32_t *cps, *low;
        size_t n, q;
        uint32_t shape = 0;
        if (w->source != source) {
            sent = 0;
            pos = 0;
            source = w->source;
        }
        n = ct_utf8_decode(w->core, &cps);
        low = xmalloc((n + 1) * sizeof(uint32_t));
        for (q = 0; q < n; q++) low[q] = lower_of(m, cps[q]);
        if (has_lower(m, cps[0])) shape |= 1;
        if (n > 1) {
            int no_up = 1, some_lo = 0;
            for (q = 0; q < n; q++) {
                if (has_upper(m, cps[q])) no_up = 0;
                if (has_lower(m, cps[q])) some_lo = 1;
            }
            if (no_up && some_lo) shape |= 2;
        }
        for (q = 0; q < n; q++) if (cps[q] >= 48 && cps[q] <= 57) { shape |= 4; break; }
        for (q = 0; q < n; q++) if (cps[q] > 127) { shape |= 8; break; }
        for (q = 0; q < n; q++) if (cps[q] == 47 || cps[q] == 46 || cps[q] == 95 || cps[q] == 45 || cps[q] == 35 || cps[q] == 64) { shape |= 16; break; }
        if (is_solo(m, cps[0])) shape |= 32;
        row[0] = fnv(low, n, 0) % 4096u;
        row[1] = (uint32_t)(OFF_PRE + fnv(low, n < 3 ? n : 3, 1) % 1024u);
        row[2] = (uint32_t)(OFF_SUF + fnv(low + (n > 3 ? n - 3 : 0), n < 3 ? n : 3, 2) % 1024u);
        row[3] = (uint32_t)(OFF_SHAPE + shape);
        row[4] = (uint32_t)(OFF_LEN + bucket(n, len_edges, 6));
        row[5] = (uint32_t)(OFF_POS + bucket(pos, pos_edges, 9));
        row[6] = (uint32_t)(OFF_LEAD + punct_class(w->lead, 0));
        row[7] = (uint32_t)(OFF_TRAIL + punct_class(w->trail, 1));
        row[8] = (uint32_t)(OFF_LINE + (w->line ? 1 : 0));
        row[9] = (uint32_t)(OFF_SENT + (sent < 3 ? sent : 3));
        row[10] = (uint32_t)(OFF_GLUE + (w->glued ? 1 : 0));
        row[11] = (uint32_t)(OFF_SOURCE + (w->source > 0 ? 1 : 0));
        row[12] = said;
        row[13] = limit;
        if (w->trail[0]) {
            uint32_t *tc;
            size_t tn = ct_utf8_decode(w->trail, &tc);
            uint32_t cls = tn ? mark(tc[tn - 1]) : 0;
            free(tc);
            if (cls == 2 || cls == 3 || cls == 5 || cls == 6) sent++;
        }
        pos++;
        free(cps);
        free(low);
    }
    return rows;
}

/* --- inference ------------------------------------------------------------------ */

static float dot(const float *a, const float *b, int n) {
    float s = 0.0f;
    int i;
    for (i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* Two scores a word: for keeping it in the title, and for leaving it out from between two others.
 * `keep` and `skip` are malloc'd with ws->n entries each. */
static void run(const Model *m, const Words *ws, long max_length, float **keep_out, float **skip_out) {
    int d = m->d, n = (int)ws->n, t, k, o, layer;
    uint32_t *rows = features(m, ws, max_length);
    float *x = xmalloc(((size_t)n * d + 1) * sizeof(float));
    float *f = xmalloc(((size_t)n * d + 1) * sizeof(float));
    float *b = xmalloc(((size_t)n * d + 1) * sizeof(float));
    float *next = xmalloc(((size_t)n * d + 1) * sizeof(float));
    float *cat = xmalloc((size_t)(3 * d + 1) * sizeof(float));
    float *keep = xmalloc(((size_t)n + 1) * sizeof(float));
    float *skip = xmalloc(((size_t)n + 1) * sizeof(float));
    for (t = 0; t < n; t++) {
        for (k = 0; k < d; k++) {
            float s = 0.0f;
            int r;
            for (r = 0; r < 14; r++) s += m->emb[(size_t)rows[t * 14 + r] * d + k];
            x[t * d + k] = tanhf(s);
        }
    }
    free(rows);
    for (layer = 0; layer < m->layers; layer++) {
        const Scan *s = &m->scans[layer];
        for (k = 0; k < d; k++) {
            float h = 0.0f;
            for (t = 0; t < n; t++) {
                h = s->a_f[k] * h + (1.0f - s->a_f[k]) * tanhf(dot(s->in_w + k * d, x + t * d, d) + s->in_b[k]);
                f[t * d + k] = h;
            }
            h = 0.0f;
            for (t = n - 1; t >= 0; t--) {
                h = s->a_b[k] * h + (1.0f - s->a_b[k]) * tanhf(dot(s->back_w + k * d, x + t * d, d) + s->back_b[k]);
                b[t * d + k] = h;
            }
        }
        for (t = 0; t < n; t++) {
            memcpy(cat, x + t * d, (size_t)d * sizeof(float));
            memcpy(cat + d, f + t * d, (size_t)d * sizeof(float));
            memcpy(cat + 2 * d, b + t * d, (size_t)d * sizeof(float));
            for (o = 0; o < d; o++) {
                next[t * d + o] = x[t * d + o] + tanhf(dot(s->mix_w + o * 3 * d, cat, 3 * d) + s->mix_b[o]);
            }
        }
        memcpy(x, next, (size_t)n * d * sizeof(float));
    }
    for (t = 0; t < n; t++) {
        keep[t] = dot(m->out_w, x + t * d, d) + m->out_b[0];
        skip[t] = dot(m->out_w + d, x + t * d, d) + m->out_b[1];
    }
    free(x);
    free(f);
    free(b);
    free(next);
    free(cat);
    *keep_out = keep;
    *skip_out = skip;
}

/* --- secrets, negation, cost ---------------------------------------------------- */

static int ends_with(const char *s, const char *suffix) {
    size_t a = strlen(s), b = strlen(suffix);
    return a >= b && memcmp(s + a - b, suffix, b) == 0;
}

static int ends_in_list(const char *s, const char *const *list) {
    size_t i;
    for (i = 0; list[i]; i++) if (ends_with(s, list[i])) return 1;
    return 0;
}

static char *lowered(const Model *m, const char *s) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(s, &cs), i;
    char *out;
    for (i = 0; i < n; i++) cs[i] = lower_of(m, cs[i]);
    out = enc(cs, n);
    free(cs);
    return out;
}

/* Whether the k-th word looks like a secret, which no title may hold: a URL with a user in it, a
 * known kind of key, a long random string, or what follows `password:` or `token=`. */
static int secret(const Model *m, const Words *ws, size_t k) {
    char *low = lowered(m, ws->v[k].core);
    size_t i, digits = 0, n = strlen(low);
    int res = 0;
    for (i = 0; i < n; i++) if (low[i] >= '0' && low[i] <= '9') digits++;
    {
        const char *p = strstr(low, "://");
        if (p && strchr(p + 3, '@')) { res = 1; goto done; }
    }
    if (ct_utf8_count(low) >= 16 && digits > 0) {
        for (i = 0; KEYS[i]; i++) if (strncmp(low, KEYS[i], strlen(KEYS[i])) == 0) { res = 1; goto done; }
    }
    {
        /* A run of 20+ lowercase letters/digits holding 3+ digits but not all digits. */
        size_t run = 0, found = 0;
        for (i = 0; i <= n; i++) {
            char c = low[i];
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
                run++;
                if (c >= '0' && c <= '9') found++;
            } else {
                if (run >= 20 && found >= 3 && found < run) { res = 1; goto done; }
                run = found = 0;
            }
        }
    }
    {
        const char *marks = "=:";
        size_t j;
        for (j = 0; marks[j]; j++) {
            const char *at = strchr(low, marks[j]);
            if (at && at > low && at[1] != '\0') {
                size_t namelen = (size_t)(at - low);
                char *name = xmalloc(namelen + 1);
                int match;
                memcpy(name, low, namelen);
                name[namelen] = '\0';
                match = ends_in_list(name, PASSWORDS) || ends_in_list(name, SECRETS);
                free(name);
                if (match) { res = 1; goto done; }
            }
        }
    }
    if (k > 0 && ws->v[k - 1].source == ws->v[k].source) {
        const char *tr = ws->v[k - 1].trail;
        if (tr[0] == ':' || tr[0] == '=') {
            char *before = lowered(m, ws->v[k - 1].core);
            int match = ends_in_list(before, PASSWORDS) || (digits > 0 && ends_in_list(before, SECRETS));
            free(before);
            if (match) { res = 1; goto done; }
        }
    }
done:
    free(low);
    return res;
}

/* --- title search --------------------------------------------------------------- */

typedef struct {
    const Model *m;
    const Words *ws;
    const float *keep, *skip;
    uint32_t *costs;
    size_t *sizes;
    int *bad, *stays;
    long max_length, min_length;
    size_t *path;
    size_t path_len;
    size_t best_len;
    int have_best;
    size_t best_reach;
    float best_total;
    size_t *best;
} Search;

static void search_go(Search *s, uint32_t spent, size_t length, float total, size_t skipped) {
    size_t reach = length < (size_t)(s->min_length < 0 ? 0 : s->min_length) ? length : (size_t)(s->min_length < 0 ? 0 : s->min_length);
    size_t from = s->path[s->path_len - 1], j;
    if (!s->have_best || reach > s->best_reach || (reach == s->best_reach && total > s->best_total)) {
        s->have_best = 1;
        s->best_reach = reach;
        s->best_total = total;
        s->best_len = s->path_len;
        memcpy(s->best, s->path, s->path_len * sizeof(size_t));
    }
    for (j = from + 1; j < s->ws->n; j++) {
        const Word *w = &s->ws->v[j];
        if (s->bad[j] || w->source != s->ws->v[from].source) return;
        if (j == from + 1 || !w->glued) {
            size_t size = length + s->sizes[j] + (w->glued ? 0 : 1);
            if (spent + s->costs[j] <= s->m->max_cost && (s->max_length < 0 || size <= (size_t)s->max_length)) {
                s->path[s->path_len++] = j;
                search_go(s, spent + s->costs[j], size, total + s->keep[j], skipped);
                s->path_len--;
            }
        }
        if ((s->max_length < 0 || (size_t)s->max_length >= ROOMY) || skipped == s->m->max_skip || s->stays[j]) return;
        total += s->skip[j];
        skipped++;
    }
}

static int negates(const Model *m, const char *core) {
    char *low = lowered(m, core);
    int res = 0;
    if (ends_with(low, "n't") || ends_with(low, "n\xe2\x80\x99t")) {
        res = 1;
    } else {
        /* Membership of the whole lowered core in the space-separated NEGATIONS list. */
        size_t n = strlen(low);
        const char *p = NEGATIONS;
        while (*p) {
            const char *e = strchr(p, ' ');
            size_t len = e ? (size_t)(e - p) : strlen(p);
            if (len == n && memcmp(p, low, n) == 0) { res = 1; break; }
            if (!e) break;
            p = e + 1;
        }
    }
    free(low);
    return res;
}

static int raised_first(const Model *m, const char *word) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(word, &cs), i;
    uint32_t up;
    int res = 0;
    if (n == 0) { free(cs); return 0; }
    if (!upper_of(m, cs[0], &up) || lower_of(m, up) != cs[0]) { free(cs); return 0; }
    for (i = 1; i < n; i++) if (has_lower(m, cs[i])) { free(cs); return 0; }
    for (i = 0; i < n; i++) if (ct_cp_in_literal(cs[i], "/._@:#")) { free(cs); return 0; }
    res = 1;
    free(cs);
    return res;
}

/* Renders the words as the message wrote them (a space unless glued), the first letter raised
 * unless that would change what the first word means. */
static char *render(const Model *m, const Words *ws, const size_t *path, size_t n_path) {
    size_t i;
    char *out;
    uint32_t *cs;
    size_t n;
    if (n_path == 0) return xstrdup("");
    out = xstrdup("");
    for (i = 0; i < n_path; i++) {
        if (i > 0 && !ws->v[path[i]].glued) str_append(&out, " ");
        str_append(&out, ws->v[path[i]].core);
    }
    if (!raised_first(m, ws->v[path[0]].core)) return out;
    n = ct_utf8_decode(out, &cs);
    if (n > 0) {
        uint32_t up;
        char *rest;
        if (upper_of(m, cs[0], &up)) {
            char *first = enc(&up, 1);
            rest = enc(cs + 1, n - 1);
            free(out);
            out = xmalloc(strlen(first) + strlen(rest) + 1);
            strcpy(out, first);
            strcat(out, rest);
            free(first);
            free(rest);
        }
    }
    free(cs);
    return out;
}

/* --- public API ----------------------------------------------------------------- */

chat_title_options chat_title_default_options(void) {
    chat_title_options o;
    o.has_max_length = 0;
    o.max_length = 0;
    o.has_min_length = 0;
    o.min_length = 0;
    o.files = NULL;
    o.n_files = 0;
    return o;
}

static int valid_options(const chat_title_options *o) {
    if (!o) return 1;
    if (o->has_max_length && o->max_length < 0) return 0;
    if (o->has_min_length && o->min_length < 0) return 0;
    return 1;
}

static void free_words_array(Word *ws, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        free(ws[i].core);
        free(ws[i].lead);
        free(ws[i].trail);
    }
    free(ws);
}

char *chat_title(const char *text, const char *const *images, size_t n_images, const chat_title_options *options) {
    const Model *m = model();
    char *prose, *statement;
    Words ws;
    size_t said, i;
    long max_length = -1, min_length = -1;
    char *out;
    if (!text) text = "";
    if (n_images && !images) {
        errno = EINVAL;
        return NULL;
    }
    if (!valid_options(options)) {
        errno = EINVAL;
        return NULL;
    }
    if (options && options->has_max_length) max_length = options->max_length;
    if (options && options->has_min_length) min_length = options->min_length;
    ct_sql_split(text, &prose, &statement);
    ws = read_words(m, prose, images, n_images);
    free(prose);
    said = says(&ws);
    if (statement[0] != '\0' && said < 2) {
        char *name = ct_sql_name(statement, max_length);
        if (name[0] != '\0') {
            free(statement);
            free_words_array(ws.v, ws.n);
            return name;
        }
        free(name);
    }
    free(statement);
    if (said == 0) {
        int any_image = 0;
        for (i = 0; i < ws.n; i++) if (ws.v[i].source > 0) any_image = 1;
        if (!any_image && options) {
            for (i = 0; i < options->n_files; i++) {
                const char *f = options->files[i];
                if (f && f[0] && (max_length < 0 || (long)ct_utf8_count(f) <= max_length)) {
                    out = xstrdup(f);
                    free_words_array(ws.v, ws.n);
                    return out;
                }
            }
        }
    }
    if (ws.n == 0) {
        free_words_array(ws.v, ws.n);
        return xstrdup("");
    }
    {
        float *keep, *skip;
        Search s;
        int *stays;
        run(m, &ws, max_length, &keep, &skip);
        memset(&s, 0, sizeof(s));
        s.m = m;
        s.ws = &ws;
        s.keep = keep;
        s.skip = skip;
        s.costs = xmalloc((ws.n + 1) * sizeof(uint32_t));
        s.sizes = xmalloc((ws.n + 1) * sizeof(size_t));
        s.bad = xmalloc((ws.n + 1) * sizeof(int));
        stays = xmalloc((ws.n + 1) * sizeof(int));
        s.stays = stays;
        for (i = 0; i < ws.n; i++) {
            uint32_t *cs;
            size_t n = ct_utf8_decode(ws.v[i].core, &cs);
            int solo = n > 0 && is_solo(m, cs[0]);
            free(cs);
            s.costs[i] = solo ? 1u : 2u;
            s.sizes[i] = n;
            s.bad[i] = secret(m, &ws, i);
            stays[i] = ws.v[i].glued || solo || negates(m, ws.v[i].core);
        }
        s.max_length = max_length;
        s.min_length = min_length < 0 ? 0 : min_length;
        s.path = xmalloc((ws.n + 1) * sizeof(size_t));
        s.best = xmalloc((ws.n + 1) * sizeof(size_t));
        for (i = 0; i < ws.n; i++) {
            if (s.bad[i] || (max_length >= 0 && s.sizes[i] > (size_t)max_length)) continue;
            s.path[0] = i;
            s.path_len = 1;
            search_go(&s, s.costs[i], s.sizes[i], keep[i], 0);
        }
        if (!s.have_best) out = xstrdup("");
        else out = render(m, &ws, s.best, s.best_len);
        free(s.path);
        free(s.best);
        free(s.costs);
        free(s.sizes);
        free(s.bad);
        free(stays);
        free(keep);
        free(skip);
    }
    free_words_array(ws.v, ws.n);
    return out;
}

int chat_title_scores(const char *text, const char *const *images, size_t n_images, float **out, size_t *n) {
    const Model *m = model();
    char *prose, *statement;
    Words ws;
    float *keep, *skip;
    if (!text || !out || !n || (n_images && !images)) {
        errno = EINVAL;
        return -1;
    }
    ct_sql_split(text, &prose, &statement);
    free(statement);
    ws = read_words(m, prose, images, n_images);
    free(prose);
    run(m, &ws, -1, &keep, &skip);
    free(skip);
    free_words_array(ws.v, ws.n);
    *out = keep;
    *n = ws.n;
    return 0;
}

int chat_title_words(const char *text, const char *const *images, size_t n_images, chat_title_word **out, size_t *n) {
    const Model *m = model();
    char *prose, *statement;
    Words ws;
    size_t i;
    chat_title_word *arr;
    if (!text || !out || !n || (n_images && !images)) {
        errno = EINVAL;
        return -1;
    }
    ct_sql_split(text, &prose, &statement);
    free(statement);
    ws = read_words(m, prose, images, n_images);
    free(prose);
    arr = xmalloc((ws.n + 1) * sizeof(chat_title_word));
    for (i = 0; i < ws.n; i++) {
        arr[i].core = xstrdup(ws.v[i].core);
        arr[i].lead = xstrdup(ws.v[i].lead);
        arr[i].trail = xstrdup(ws.v[i].trail);
        arr[i].line = ws.v[i].line;
        arr[i].glued = ws.v[i].glued;
        arr[i].source = ws.v[i].source;
    }
    *out = arr;
    *n = ws.n;
    free_words_array(ws.v, ws.n);
    return 0;
}

void chat_title_free(void *p) {
    free(p);
}

void chat_title_words_free(chat_title_word *ws, size_t n) {
    size_t i;
    if (!ws) return;
    for (i = 0; i < n; i++) {
        free(ws[i].core);
        free(ws[i].lead);
        free(ws[i].trail);
    }
    free(ws);
}
