/* SQL in a message (SPEC.md): cut out of it, so the model reads what the person says, and named
 * by rule when the person says nothing. Mirrors python/chat_title/sql.py function by function. */
#include "sql.h"
#include "utf8.h"

#include <stdlib.h>
#include <string.h>

static const char *const VERBS[] = {"SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "TRUNCATE", "WITH", "EXPLAIN", NULL};
static const char *const KINDS[] = {"TABLE", "INDEX", "VIEW", "FUNCTION", "TRIGGER", "TYPE", "SCHEMA", "DATABASE", "SEQUENCE", "ROLE", "USER", "POLICY", "EXTENSION", "PROCEDURE", NULL};
/* Words between a verb and what it acts on. */
static const char *const NOISE[] = {"OR", "REPLACE", "UNIQUE", "TEMP", "TEMPORARY", "MATERIALIZED", "CONCURRENTLY", "IF", "NOT", "EXISTS", "ONLY", "INTO", "FROM", "COLUMN", "IGNORE", NULL};
/* Words, besides VERBS, a line of a statement may start with. */
static const char *const STARTS[] = {
    "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "FULL", "CROSS", "ON", "AND", "OR", "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET", "UNION", "VALUES", "SET", "RETURNING", "CASE",
    "WHEN", "THEN", "ELSE", "END", "AS", "USING", "WINDOW", "FETCH", "BEGIN", "COMMIT", "EXCEPT", "INTERSECT", NULL};
static const char *const SUMS[] = {"COUNT", "SUM", "AVG", "MIN", "MAX", NULL};
/* Functions with a FROM of their own. */
static const char *const FROMS[] = {"EXTRACT", "SUBSTRING", "TRIM", "OVERLAY", "POSITION", NULL};
/* What may come between EXPLAIN and its statement. */
static const char *const PLAN[] = {"ANALYZE", "VERBOSE", "BUFFERS", "FORMAT", "JSON", "TEXT", "QUERY", "PLAN", "ON", "TRUE", "(", ")", ",", "=", NULL};
static const char *const CHANGES[] = {"ADD", "DROP", "ALTER", "RENAME", NULL};
static const char *const SYMBOLS = "(),=;*<>_`\"";

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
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

/* ASCII only, so every runtime agrees. */
static char *upper_dup(const char *s) {
    char *p = xstrdup(s), *q;
    for (q = p; *q; q++) if (*q >= 'a' && *q <= 'z') *q = (char)(*q - 32);
    return p;
}

static int in_list(const char *s, const char *const *list) {
    size_t i;
    for (i = 0; list[i]; i++) if (strcmp(s, list[i]) == 0) return 1;
    return 0;
}

static int named(uint32_t c) {
    return c == '_' || c == '$' || c == '.' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c > 127;
}

static int quote(uint32_t c) {
    return c == '"' || c == '`' || c == '[' || c == ']';
}

static int symbol(const uint32_t *s, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) if (s[i] < 128 && s[i] != 0 && strchr(SYMBOLS, (int)s[i])) return 1;
    return 0;
}

/* --- code point string buffers ------------------------------------------------ */

typedef struct {
    uint32_t *v;
    size_t n, cap;
} Buf;

static void buf_push(Buf *b, uint32_t c) {
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 64;
        b->v = realloc(b->v, b->cap * sizeof(uint32_t));
        if (!b->v) abort();
    }
    b->v[b->n++] = c;
}

static void buf_add(Buf *b, const uint32_t *s, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) buf_push(b, s[i]);
}

/* --- string lists ------------------------------------------------------------- */

typedef struct {
    char **v;
    size_t n, cap;
} Strs;

static void strs_push(Strs *t, char *s) {
    if (t->n == t->cap) {
        t->cap = t->cap ? t->cap * 2 : 16;
        t->v = realloc(t->v, t->cap * sizeof(char *));
        if (!t->v) abort();
    }
    t->v[t->n++] = s;
}

static void strs_insert(Strs *t, char *s) {
    strs_push(t, NULL);
    memmove(t->v + 1, t->v, (t->n - 1) * sizeof(char *));
    t->v[0] = s;
}

static void strs_free(Strs *t) {
    size_t i;
    for (i = 0; i < t->n; i++) free(t->v[i]);
    free(t->v);
    t->v = NULL;
    t->n = t->cap = 0;
}

/* Names, numbers and `( ) , * = ;` of a statement, without its quotes, strings and comments. */
static Strs lex(const uint32_t *s, size_t n) {
    Strs out = {NULL, 0, 0};
    size_t i = 0;
    while (i < n) {
        uint32_t c = s[i];
        if (c == '\'') {
            i++;
            while (i < n && s[i] != '\'') i++;
            i++;
        } else if (c == '-' && i + 1 < n && s[i + 1] == '-') {
            while (i < n && s[i] != '\n') i++;
        } else if (c == '(' || c == ')' || c == ',' || c == '*' || c == '=' || c == ';') {
            char *t = xmalloc(2);
            t[0] = (char)c;
            t[1] = '\0';
            strs_push(&out, t);
            i++;
        } else if (named(c)) {
            size_t j = i, k, m = 0;
            uint32_t *tmp;
            /* A quoted schema."table" is one name. */
            while (j < n && (named(s[j]) || (quote(s[j]) && ((j > 0 && s[j - 1] == '.') || (j + 1 < n && s[j + 1] == '.'))))) j++;
            tmp = xmalloc((j - i + 1) * sizeof(uint32_t));
            for (k = i; k < j; k++) if (!quote(s[k])) tmp[m++] = s[k];
            strs_push(&out, enc(tmp, m));
            free(tmp);
            i = j;
        } else {
            i++;
        }
    }
    return out;
}

static char *join3(const char *a, const char *b, const char *c) {
    size_t n = strlen(a) + strlen(b) + strlen(c);
    char *out = xmalloc(n + 1);
    out[0] = '\0';
    strcat(out, a);
    strcat(out, b);
    strcat(out, c);
    return out;
}

/* The name itself, without its schema or table. */
static char *last_name(const char *s) {
    size_t a = 0, b = strlen(s), start, len;
    char *out;
    while (a < b && s[a] == '.') a++;
    while (b > a && s[b - 1] == '.') b--;
    if (a == b) return xstrdup(s);
    start = b;
    while (start > a && s[start - 1] != '.') start--;
    len = b - start;
    out = xmalloc(len + 1);
    memcpy(out, s + start, len);
    out[len] = '\0';
    return out;
}

static int starts_named(const char *s) {
    unsigned char c = (unsigned char)s[0];
    if (c == 0) return 0;
    return c >= 128 || c == '_' || c == '$' || c == '.' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

/* --- naming ------------------------------------------------------------------- */

static void selects(const Strs *ts, char *const *up, Strs *out) {
    size_t n = ts->n, k, n_tables = 0, n_ctes = 0, n_calls = 0, n_seen = 0;
    char **tables = xmalloc((n + 1) * sizeof(char *));
    char **ctes = xmalloc((n + 1) * sizeof(char *));
    char **calls = xmalloc((n + 1) * sizeof(char *));
    char **seen = xmalloc((n + 1) * sizeof(char *));
    char *total = NULL, *by = NULL;

#define AT(kk) ((kk) < n ? ts->v[kk] : "")
#define UPAT(kk) ((kk) < n ? up[kk] : "")
    for (k = 0; k < n; k++) {
        const char *t = up[k];
        const char *after = AT(k + 1);
        if (strcmp(t, "(") == 0) {
            calls[n_calls++] = k > 0 ? up[k - 1] : "";
        } else if (strcmp(t, ")") == 0) {
            if (n_calls) n_calls--;
        } else if (strcmp(t, "AS") == 0 && strcmp(after, "(") == 0 && strcmp(up[0], "WITH") == 0) {
            ctes[n_ctes++] = k > 0 ? up[k - 1] : "";
        } else if (in_list(t, SUMS) && strcmp(after, "(") == 0 && !total) {
            const char *a0 = AT(k + 2), *a1 = AT(k + 3), *a2 = AT(k + 4);
            char *u0 = upper_dup(a0);
            if (strcmp(a0, ")") == 0) {
                total = join3(t, "()", "");
            } else if (strcmp(a1, ")") == 0) {
                char *ln = last_name(a0);
                total = join3(t, "(", ln);
                free(ln);
                total = realloc(total, strlen(total) + 2);
                strcat(total, ")");
            } else if (strcmp(a2, ")") == 0 && strcmp(u0, "DISTINCT") == 0) {
                char *ln = last_name(a1);
                total = join3(t, "(DISTINCT ", ln);
                free(ln);
                total = realloc(total, strlen(total) + 2);
                strcat(total, ")");
            } else {
                total = xstrdup(t);
            }
            free(u0);
        } else if ((strcmp(t, "FROM") == 0 || strcmp(t, "JOIN") == 0) && starts_named(after)) {
            char *u = upper_dup(after);
            int skip = strcmp(u, "SELECT") == 0 || strcmp(u, "LATERAL") == 0 || (n_calls && in_list(calls[n_calls - 1], FROMS));
            free(u);
            if (!skip) tables[n_tables++] = (char *)after;
        } else if (strcmp(t, "GROUP") == 0 && strcmp(UPAT(k + 1), "BY") == 0 && !by && starts_named(AT(k + 2)) && !(AT(k + 2)[0] >= '0' && AT(k + 2)[0] <= '9') && strcmp(AT(k + 3), "(") != 0) {
            char *ln = last_name(AT(k + 2));
            by = join3(" BY ", ln, "");
            free(ln);
        }
    }
#undef AT
#undef UPAT
    for (k = 0; k < n_tables; k++) {
        char *u = upper_dup(tables[k]);
        char *ln = last_name(tables[k]);
        int in_ctes = 0, dup = 0, i;
        for (i = 0; i < (int)n_ctes; i++) if (strcmp(u, ctes[i]) == 0) in_ctes = 1;
        for (i = 0; i < (int)n_seen; i++) if (strcmp(ln, seen[i]) == 0) dup = 1;
        if (!in_ctes && !dup) seen[n_seen++] = ln;
        else free(ln);
        free(u);
    }
    if (n_seen > 0) {
        char *head = join3(total ? total : "SELECT", " FROM ", seen[0]);
        char *both = n_seen > 1 ? join3(head, ", ", seen[1]) : xstrdup(head);
        strs_push(out, join3(both, by ? by : "", ""));
        strs_push(out, join3(head, by ? by : "", ""));
        strs_push(out, xstrdup(head));
        strs_push(out, xstrdup(seen[0]));
        free(both);
        free(head);
    }
    for (k = 0; k < n_seen; k++) free(seen[k]);
    free(seen);
    free(total);
    free(by);
    free(tables);
    free(ctes);
    free(calls);
}

static void forms_of(const Strs *ts, char *const *up, Strs *out) {
    size_t n = ts->n, k, i;
    const char *verb;
    char *head, *what;
    size_t *rest;
    size_t n_rest = 0;
    if (n == 0) return;
    verb = up[0];
    if (strcmp(verb, "SELECT") == 0 || strcmp(verb, "WITH") == 0) {
        selects(ts, up, out);
        return;
    }
    k = 1;
    head = xstrdup(verb);
    if (strcmp(verb, "CREATE") == 0 || strcmp(verb, "ALTER") == 0 || strcmp(verb, "DROP") == 0) {
        while (k < n && !in_list(up[k], KINDS)) k++;
        if (k < n) {
            char *h2 = join3(head, " ", up[k]);
            free(head);
            head = h2;
        }
        k++;
    } else if (strcmp(verb, "INSERT") == 0) {
        free(head);
        head = xstrdup("INSERT INTO");
    } else if (strcmp(verb, "DELETE") == 0) {
        free(head);
        head = xstrdup("DELETE FROM");
    }
    while (k < n && (in_list(up[k], NOISE) || strcmp(up[k], "TABLE") == 0)) k++;
    if (k >= n || !starts_named(ts->v[k]) || in_list(up[k], CHANGES) || strcmp(up[k], "SET") == 0) {
        free(head);
        return;
    }
    what = last_name(ts->v[k]);
    strs_push(out, join3(head, " ", what));
    strs_push(out, xstrdup(what));
    rest = xmalloc((n + 1) * sizeof(size_t));
    for (i = k + 1; i < n; i++) if (!in_list(up[i], NOISE)) rest[n_rest++] = i;
    if (strcmp(verb, "UPDATE") == 0) {
        size_t set = n;
        for (i = 0; i < n; i++) if (strcmp(up[i], "SET") == 0) { set = i; break; }
        if (set < n && set + 1 < n) {
            char *ln = last_name(ts->v[set + 1]);
            char *form = join3("UPDATE ", what, " SET ");
            form = realloc(form, strlen(form) + strlen(ln) + 1);
            strcat(form, ln);
            strs_insert(out, form);
            free(ln);
        }
    }
    if (strcmp(verb, "ALTER") == 0 && n_rest > 1 && in_list(up[rest[0]], CHANGES) && starts_named(ts->v[rest[1]])) {
        char *ln = last_name(ts->v[rest[1]]);
        char *form = join3(head, " ", what);
        form = realloc(form, strlen(form) + strlen(up[rest[0]]) + strlen(ln) + 3);
        strcat(form, " ");
        strcat(form, up[rest[0]]);
        strcat(form, " ");
        strcat(form, ln);
        strs_insert(out, form);
        free(ln);
    }
    free(rest);
    free(head);
    free(what);
}

/* The forms of a statement, fullest first. */
static Strs forms_for(const Strs *ts_in) {
    Strs out = {NULL, 0, 0};
    Strs ts = {NULL, 0, 0};
    char **up;
    size_t i, k = 0;
    if (ts_in->n == 0) return out;
    {
        char *u0 = upper_dup(ts_in->v[0]);
        if (strcmp(u0, "EXPLAIN") == 0) {
            k = ts_in->n;
            for (i = 1; i < ts_in->n; i++) {
                char *u = upper_dup(ts_in->v[i]);
                if (in_list(u, VERBS)) { k = i; free(u); break; }
                free(u);
            }
        }
        free(u0);
    }
    for (i = k; i < ts_in->n; i++) strs_push(&ts, xstrdup(ts_in->v[i]));
    up = xmalloc((ts.n + 1) * sizeof(char *));
    for (i = 0; i < ts.n; i++) up[i] = upper_dup(ts.v[i]);
    forms_of(&ts, up, &out);
    for (i = 0; i < ts.n; i++) free(up[i]);
    free(up);
    strs_free(&ts);
    return out;
}

/* A title for a statement: what it does and to what, the fullest form that fits max_length (a
 * value < 0 means no limit); an allocated "" when none. */
char *ct_sql_name(const char *statement, long max_length) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(statement, &cs);
    Strs toks = lex(cs, n);
    Strs forms;
    char *out = NULL;
    size_t i;
    free(cs);
    forms = forms_for(&toks);
    for (i = 0; i < forms.n; i++) {
        if (max_length < 0 || (long)ct_utf8_count(forms.v[i]) <= max_length) {
            out = xstrdup(forms.v[i]);
            break;
        }
    }
    if (!out) out = xstrdup("");
    strs_free(&forms);
    strs_free(&toks);
    return out;
}

/* --- statement detection ------------------------------------------------------- */

static int among(char *const *rest, size_t n, size_t a, size_t b, const char *t) {
    size_t i;
    for (i = a; i < b && i < n; i++) if (strcmp(rest[i], t) == 0) return 1;
    return 0;
}

/* Whether `s`, cut from one of VERBS on, is SQL that name() can name. `loud` is whether that verb
 * is in capitals; in small letters it could be prose, so `s` must also hold a symbol. */
static int statement_ok(const uint32_t *s, size_t n, int loud) {
    size_t cut = n < 600 ? n : 600;
    Strs toks = lex(s, cut);
    char **up;
    size_t i, m;
    int ok = 0;
    up = xmalloc((toks.n + 1) * sizeof(char *));
    for (i = 0; i < toks.n; i++) up[i] = upper_dup(toks.v[i]);
    m = toks.n;
    if (m > 0 && strcmp(up[0], "EXPLAIN") == 0) {
        size_t k = 1;
        while (k < m && in_list(up[k], PLAN)) k++;
        if (k == m || strcmp(up[k], "EXPLAIN") == 0 || !in_list(up[k], VERBS)) goto done;
        for (i = 0; i < k; i++) free(up[i]);
        memmove(up, up + k, (m - k) * sizeof(char *));
        m -= k;
    }
    if (m == 0) goto done;
    {
        const char *verb = up[0];
        char **rest = up + 1;
        size_t r = m - 1;
        if (strcmp(verb, "SELECT") == 0) {
            ok = among(rest, r, 0, r, "FROM");
        } else if (strcmp(verb, "INSERT") == 0 || strcmp(verb, "DELETE") == 0) {
            ok = among(rest, r, 0, 2, "INTO") || among(rest, r, 0, 2, "FROM");
        } else if (strcmp(verb, "UPDATE") == 0) {
            ok = among(rest, r, 1, 4, "SET");
        } else if (strcmp(verb, "WITH") == 0) {
            ok = among(rest, r, 1, 3, "AS") && among(rest, r, 2, 5, "(");
        } else if (strcmp(verb, "TRUNCATE") == 0) {
            ok = loud || (r > 0 && strcmp(rest[0], "TABLE") == 0);
        } else {
            for (i = 0; i < r; i++) {
                if (!in_list(rest[i], NOISE)) { ok = in_list(rest[i], KINDS); break; }
            }
        }
    }
done:
    for (i = 0; i < m; i++) free(up[i]);
    free(up);
    if (ok && (loud || symbol(s, n))) {
        /* name() lexes the whole statement, not the 600-cut. */
        Strs full = lex(s, n);
        Strs forms = forms_for(&full);
        ok = forms.n > 0;
        strs_free(&forms);
        strs_free(&full);
    } else {
        ok = 0;
    }
    strs_free(&toks);
    return ok;
}

/* Whether a line after a statement's first is still part of it. */
static int goes_on(const uint32_t *line, size_t n) {
    size_t a = 0, b = n;
    while (a < b && (line[a] == ' ' || line[a] == '\t' || line[a] == '\r')) a++;
    while (b > a && (line[b - 1] == ' ' || line[b - 1] == '\t' || line[b - 1] == '\r')) b--;
    if (a == b) return 0;
    if (line[b - 1] == '?' || line[b - 1] == 0xFF1F || line[b - 1] == 0x61F) return 0;
    if (b - a >= 3 && line[a] == '`' && line[a + 1] == '`' && line[a + 2] == '`') return 0;
    {
        size_t cut = (b - a) < 200 ? (b - a) : 200;
        Strs ts = lex(line + a, cut);
        char *first = ts.n ? upper_dup(ts.v[0]) : xstrdup("");
        int res = in_list(first, STARTS) || in_list(first, VERBS);
        free(first);
        strs_free(&ts);
        if (res) return 1;
    }
    if (!named(line[a])) return 1;
    return line[a] < 128 && symbol(line + a, b - a);
}

/* Where the statement that starts at `a` ends: after a `;`, before a dash or the backtick that
 * closes it, or before the first line that is not SQL any more. */
static size_t finish(const uint32_t *text, size_t n, size_t a) {
    int ticked = a > 0 && text[a - 1] == '`' && !(a >= 3 && text[a - 3] == '`' && text[a - 2] == '`' && text[a - 1] == '`');
    size_t k;
    for (k = a; k < n; k++) {
        uint32_t c = text[k];
        if (c == ';') return k + 1;
        if (c == 0x2014) return k;
        if (c == '`' && ticked) return k;
        if (c == '\n') {
            size_t end = k + 1;
            while (end < n && text[end] != '\n') end++;
            if (!goes_on(text + k + 1, end - (k + 1))) return k;
        }
    }
    return n;
}

/* Where the first statement from `k` on starts, or the end of the text. */
static size_t begin(const uint32_t *text, size_t n, size_t k) {
    uint32_t before = '\n';
    while (k < n) {
        size_t e;
        if (!named(text[k])) {
            if (text[k] != ' ' && text[k] != '\t' && text[k] != '\r') before = text[k];
            k++;
            continue;
        }
        e = k;
        while (e < n && named(text[e])) e++;
        if (e - k <= 8) {
            char *word = enc(text + k, e - k);
            char *up = upper_dup(word);
            int loud = strcmp(word, up) == 0;
            int is_verb = in_list(up, VERBS);
            int before_ok = loud || before == '\n' || before == ':' || before == '`' || before == '?' || before == '!' || before == '.' || before == ',';
            free(word);
            free(up);
            if (is_verb && before_ok && statement_ok(text + k, finish(text, n, k) - k, loud)) return k;
        }
        before = 'a';
        k = e;
    }
    return n;
}

void ct_sql_split(const char *text, char **prose, char **statement) {
    uint32_t *cs;
    size_t n = ct_utf8_decode(text, &cs);
    size_t cut = n < 20000 ? n : 20000;
    const uint32_t *head = cs;
    const uint32_t *rest = cs + cut;
    size_t rest_n = n - cut;
    Buf said = {NULL, 0, 0};
    Buf first = {NULL, 0, 0};
    size_t k = 0;
    for (;;) {
        size_t a = begin(head, cut, k);
        buf_add(&said, head + k, a - k);
        if (a == cut) break;
        k = finish(head, cut, a);
        if (first.n == 0) buf_add(&first, head + a, k - a);
        buf_push(&said, '\n');
    }
    if (first.n > 0) {
        /* Drop the code fences' lines: a line whose left-trimmed start is ``` goes. */
        Buf filtered = {NULL, 0, 0};
        size_t i = 0;
        int started = 0;
        while (1) {
            size_t j = i, t;
            int keep;
            while (j < said.n && said.v[j] != '\n') j++;
            t = i;
            while (t < j && (said.v[t] == ' ' || said.v[t] == '\t' || said.v[t] == '\r')) t++;
            keep = !(j - t >= 3 && said.v[t] == '`' && said.v[t + 1] == '`' && said.v[t + 2] == '`');
            if (keep) {
                if (started) buf_push(&filtered, '\n');
                buf_add(&filtered, said.v + i, j - i);
                started = 1;
            }
            if (j >= said.n) break;
            i = j + 1;
        }
        free(said.v);
        said = filtered;
    }
    buf_add(&said, rest, rest_n);
    *prose = enc(said.v, said.n);
    *statement = enc(first.v, first.n);
    free(said.v);
    free(first.v);
    free(cs);
}
