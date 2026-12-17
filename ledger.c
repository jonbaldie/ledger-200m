#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    FIELDS = 128, CODE = 64, HIDDEN = 5000, WIDE = 9904,
    HALF = HIDDEN * (FIELDS + 2 * WIDE + CODE),
    MASK_WIDE = 9872, BUCKETS = 5, QUARTER = 32,
    MASK_ENCODER = HIDDEN * (2 * FIELDS + 2 * MASK_WIDE + CODE),
    MASK_DECODER = HIDDEN * (CODE + 2 * MASK_WIDE + FIELDS),
    HISTORY = 2 * FIELDS, JOINT = HISTORY + FIELDS,
    FORECAST_WIDE = 9808, FORECAST_BUCKETS = 6,
    FORECAST_ENCODER = HIDDEN * (2 * HISTORY + 2 * FORECAST_WIDE + CODE),
    FORECAST_DECODER = HIDDEN * (CODE + 2 * FORECAST_WIDE + FIELDS),
    EXPERTS = 15, EXPERT_BYTES = 2 * HALF * sizeof(float)
};
_Static_assert(2 * HALF == 200000000, "LEDGER01 parameter count");
_Static_assert(MASK_ENCODER + MASK_DECODER == 2 * HALF, "LEDGERM1 parameter count");
_Static_assert(FORECAST_ENCODER + FORECAST_DECODER == 2 * HALF, "LEDGERF1 parameter count");
_Static_assert(MASK_WIDE <= WIDE && FORECAST_WIDE <= WIDE, "wide layer buffer");
_Static_assert(2LL * HALF * EXPERTS == 3000000000LL, "LEDGER03 parameter count");
_Static_assert((FIELDS | CODE | HIDDEN | WIDE | MASK_WIDE | FORECAST_WIDE) % 4 == 0,
               "four-wide dot products");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "binary32 required");

typedef struct {
    const char *magic, *moe_magic;
    int inputs, columns, width, encoder, buckets;
    int cut_offsets[FORECAST_BUCKETS + 1];
} Layout;

static const Layout autoencoder = {
    "LEDGER01", "LEDGER03", FIELDS, FIELDS, WIDE, HALF, 0, {0, EXPERTS - 1}
};
static const Layout masked = {
    "LEDGERM1", NULL, FIELDS, FIELDS, MASK_WIDE, MASK_ENCODER, BUCKETS, {0}
};
static const Layout forecast = {
    "LEDGERF1", "LEDGERF3", HISTORY, JOINT, FORECAST_WIDE, FORECAST_ENCODER,
    FORECAST_BUCKETS, {0, 2, 3, 6, 7, 8, EXPERTS - FORECAST_BUCKETS}
};

typedef struct {
    const Layout *layout;
    FILE *file;
    long weights_offset;
    int cut_count, active;
    float cuts[EXPERTS - 1];
    float scale[JOINT], mean[JOINT], std[JOINT];
    float basis[HISTORY * HISTORY], sigma[HISTORY];
    float covariance[JOINT * JOINT], calibration[FORECAST_BUCKETS * FIELDS];
    double lower[JOINT][JOINT];
    float weights[2 * HALF];
} Model;

static bool read_array(FILE *file, float *a, size_t n) {
    if (fread(a, sizeof(float), n, file) != n) return false;
    const uint16_t one = 1;
    if (*(const unsigned char *)&one == 0) {
        for (size_t i = 0; i < n; ++i) {
            unsigned char *p = (unsigned char *)&a[i];
            unsigned char bytes[] = {p[3], p[2], p[1], p[0]};
            memcpy(p, bytes, sizeof bytes);
        }
    }
    for (size_t i = 0; i < n; ++i)
        if (!isfinite(a[i])) return false;
    return true;
}

static bool partial_cholesky(Model *m, const int *order, int known) {
    int n = m->layout->columns;
    double (*lower)[JOINT] = m->lower;
    for (int i = 0; i < n; ++i) {
        const float *row = m->covariance + order[i] * n;
        double variance = row[order[i]];
        for (int j = 0; j < i && j < known; ++j) {
            double v = row[order[j]];
            for (int k = 0; k < j; ++k) v -= lower[i][k] * lower[j][k];
            lower[i][j] = v / lower[j][j];
            variance -= lower[i][j] * lower[i][j];
        }
        if (!(variance > 0)) return false;
        lower[i][i] = sqrt(variance);
    }
    return true;
}

static bool positive(const float *values, int n) {
    for (int i = 0; i < n; ++i)
        if (values[i] <= 0) return false;
    return true;
}

static bool load_mask_stats(FILE *file, Model *m) {
    int n = m->layout->columns, bands = m->layout->buckets * FIELDS;
    if (!read_array(file, m->covariance, n * n) ||
        !read_array(file, m->calibration, bands)) return false;
    if (!positive(m->calibration, bands)) return false;
    int order[JOINT];
    for (int i = 0; i < n; ++i) {
        order[i] = i;
        for (int j = 0; j < i; ++j)
            if (m->covariance[i * n + j] != m->covariance[j * n + i]) return false;
    }
    return partial_cholesky(m, order, n);
}

static int routing_groups(const Layout *layout) {
    return layout->buckets ? layout->buckets : 1;
}

static bool read_header(FILE *file, Model *m) {
    const Layout *layout = m->layout;
    char magic[8];
    if (fread(magic, 1, sizeof magic, file) != sizeof magic) return false;
    if (!memcmp(magic, layout->magic, sizeof magic)) m->cut_count = 0;
    else if (layout->moe_magic && !memcmp(magic, layout->moe_magic, sizeof magic))
        m->cut_count = layout->cut_offsets[routing_groups(layout)];
    else return false;
    return true;
}

static bool read_transform(FILE *file, Model *m) {
    int columns = m->layout->columns, inputs = m->layout->inputs;
    return read_array(file, m->scale, columns) && positive(m->scale, columns)
        && read_array(file, m->mean, columns)
        && read_array(file, m->std, columns) && positive(m->std, columns)
        && read_array(file, m->basis, inputs * inputs)
        && read_array(file, m->sigma, inputs) && positive(m->sigma, inputs);
}

static bool valid_cuts(const Model *m) {
    const Layout *layout = m->layout;
    for (int group = 0; group < routing_groups(layout); ++group) {
        int start = layout->cut_offsets[group];
        for (int i = start; i < layout->cut_offsets[group + 1]; ++i) {
            if (layout == &forecast && fabsf(m->cuts[i]) >= 6) return false;
            if (i > start && m->cuts[i] <= m->cuts[i - 1]) return false;
        }
    }
    return true;
}

static bool load_experts(FILE *file, Model *m) {
    if (LONG_MAX < INT64_MAX || !read_array(file, m->cuts, m->cut_count)) return false;
    if (!valid_cuts(m)) return false;
    m->file = file;
    m->active = -1;
    m->weights_offset = ftell(file);
    return m->weights_offset >= 0 && fseek(file, 0, SEEK_END) == 0 &&
        ftell(file) == m->weights_offset + 1LL * EXPERT_BYTES * EXPERTS;
}

static bool load(FILE *file, Model *m, const Layout *layout) {
    m->layout = layout;
    if (!read_header(file, m) || !read_transform(file, m)) return false;
    if (layout->buckets && !load_mask_stats(file, m)) return false;
    if (m->cut_count) return load_experts(file, m);
    m->active = 0;
    return read_array(file, m->weights, 2 * HALF)
        && fgetc(file) == EOF && !ferror(file);
}

static bool valid_number(double value) {
    return isfinite(value) && fabs(value) <= FLT_MAX;
}

static bool select_expert(Model *m, int group, double score) {
    if (!m->cut_count) return true;
    if (!valid_number(score)) return false;
    int cut = m->layout->cut_offsets[group];
    int end = m->layout->cut_offsets[group + 1];
    while (cut < end && (float)score >= m->cuts[cut]) ++cut;
    int expert = group + cut;
    if (expert == m->active) return true;
    long offset = m->weights_offset + (long)expert * EXPERT_BYTES;
    if (fseek(m->file, offset, SEEK_SET) || !read_array(m->file, m->weights, 2 * HALF)) {
        fprintf(stderr, "Cannot load expert %d\n", expert);
        return false;
    }
    m->active = expert;
    return true;
}

static double dot(const float *w, const double *x, int n) {
    double a = 0, b = 0, c = 0, d = 0;
    for (int j = 0; j < n; j += 4) {
        a += w[j] * x[j];
        b += w[j + 1] * x[j + 1];
        c += w[j + 2] * x[j + 2];
        d += w[j + 3] * x[j + 3];
    }
    return (a + b) + (c + d);
}

static bool network(const float *weights, const double *input, int in, int width,
                    double *output, int out) {
    double hidden[HIDDEN], wide[WIDE];
    const int widths[] = {in, HIDDEN, width, HIDDEN, out};
    double *buffers[] = {hidden, wide, hidden, output};
    for (int layer = 0; layer < 4; ++layer) {
        for (int i = 0; i < widths[layer + 1]; ++i) {
            double x = dot(weights, input, widths[layer]);
            weights += widths[layer];
            if (!valid_number(x)) return false;
            if (layer != 3) {
                double t = exp(-fabs(x));
                x = (x < 0 ? x * t : x) / (1 + t);
            }
            buffers[layer][i] = x;
        }
        input = buffers[layer];
    }
    return true;
}

static double standardize(const Model *m, int i, double raw) {
    return (asinh(raw / m->scale[i]) - m->mean[i]) / m->std[i];
}

static double amount(const Model *m, int i, double x) {
    return m->scale[i] * sinh(x * m->std[i] + m->mean[i]);
}

static bool encode(Model *m, const double *raw, double *z) {
    double x[FIELDS], c[FIELDS], w[FIELDS];
    for (int i = 0; i < FIELDS; ++i)
        x[i] = standardize(m, i, raw[i]);
    for (int i = 0; i < FIELDS; ++i) {
        c[i] = dot(m->basis + i * FIELDS, x, FIELDS);
        w[i] = c[i] / m->sigma[i];
    }
    if (!select_expert(m, 0, c[0]) || !network(m->weights, w, FIELDS, WIDE, z, CODE)) return false;
    for (int i = 0; i < CODE; ++i) z[i] = c[i] + 0.01 * z[i];
    if (m->active > 0) z[0] = fmax(z[0], m->cuts[m->active - 1]);
    if (m->active < m->cut_count) z[0] = fmin(z[0], nextafterf(m->cuts[m->active], -INFINITY));
    return true;
}

static bool decode(Model *m, const double *z, double *raw) {
    double w[CODE], d[FIELDS], x[FIELDS] = {0};
    for (int i = 0; i < CODE; ++i) w[i] = z[i] / m->sigma[i];
    if (!select_expert(m, 0, z[0]) || !network(m->weights + HALF, w, CODE, WIDE, d, FIELDS)) return false;
    for (int i = 0; i < FIELDS; ++i) {
        d[i] *= 0.05;
        if (i < CODE) d[i] += z[i];
        for (int j = 0; j < FIELDS; ++j) x[j] += m->basis[i * FIELDS + j] * d[i];
    }
    for (int i = 0; i < FIELDS; ++i)
        raw[i] = amount(m, i, x[i]);
    return true;
}

static bool has_triple(const bool *observed) {
    return observed[96] && observed[112] && observed[114];
}

static int sparse_forecast_bucket(const bool *observed, int known) {
    if (known == 6 && has_triple(observed) && has_triple(observed + FIELDS)) return 0;
    if (known == 3 && has_triple(observed + FIELDS)) return 1;
    return 2;
}

static int forecast_bucket(const bool *observed, int known) {
    if (known <= 32) return sparse_forecast_bucket(observed, known);
    if (known == HISTORY) return 3;
    if (known == FIELDS) {
        for (int i = 0; i < FIELDS; ++i)
            if (observed[i]) return 5;
        return 4;
    }
    return 5;
}

static int missing_pattern(const bool *observed, int missing) {
    int by_quarter[FIELDS / QUARTER] = {0}, by_field[QUARTER] = {0};
    for (int i = 0; i < FIELDS; ++i) {
        if (observed[i]) continue;
        if (missing == QUARTER && ++by_quarter[i / QUARTER] == missing) return 1;
        if (missing == FIELDS / QUARTER && ++by_field[i % QUARTER] == missing) return 2;
    }
    return 4;
}

static int calibration_bucket(const bool *observed, int known) {
    if (known == 3 && has_triple(observed)) return 0;
    if (known <= 16) return 3;
    return missing_pattern(observed, FIELDS - known);
}

static int order_columns(const Layout *layout, const bool *observed, int *order) {
    int columns = layout->columns, inputs = layout->inputs;
    int known = 0, tail = columns;
    for (int i = 0; i < columns; ++i) {
        if (i < inputs && observed[i]) order[known++] = i;
        else order[--tail] = i;
    }
    return known;
}

static bool conditional_mean(Model *m, const int *order, int known,
                             const double *raw, double *base) {
    int columns = m->layout->columns;
    double y[HISTORY];
    if (!partial_cholesky(m, order, known)) return false;
    for (int i = 0; i < columns; ++i) {
        int col = order[i];
        double projection = 0;
        for (int j = 0; j < known && j < i; ++j) projection += m->lower[i][j] * y[j];
        if (i < known) {
            base[col] = standardize(m, col, raw[col]);
            y[i] = (base[col] - projection) / m->lower[i][i];
        } else {
            base[col] = projection;
        }
    }
    return true;
}

static bool predict_correction(Model *m, const bool *observed, const double *base,
                               int bucket, double *correction) {
    const Layout *layout = m->layout;
    int inputs = layout->inputs;
    double input[2 * HISTORY], z[CODE];
    for (int i = 0; i < inputs; ++i) {
        double pc = dot(m->basis + i * inputs, base, inputs) / m->sigma[i];
        input[i] = fmin(6, fmax(-6, pc));
        input[inputs + i] = observed[i] ? 1 : -1;
    }
    return select_expert(m, bucket, input[0])
        && network(m->weights, input, 2 * inputs, layout->width, z, CODE)
        && network(m->weights + layout->encoder, z, CODE, layout->width, correction, FIELDS);
}

static bool estimate_missing(Model *m, const bool *observed, double *raw, bool intervals,
                             const int *order, int known) {
    const Layout *layout = m->layout;
    int columns = layout->columns, target = columns - FIELDS;
    double base[JOINT], correction[FIELDS];
    int bucket = layout == &forecast ? forecast_bucket(observed, known)
                                     : calibration_bucket(observed, known);
    if (!conditional_mean(m, order, known, raw, base)) return false;
    if (!predict_correction(m, observed, base, bucket, correction)) return false;
    for (int i = known; i < columns; ++i) {
        int col = order[i];
        if (col < target) continue;
        int out = col - target;
        double sd = m->lower[i][i];
        double x = base[col] + sd * 0.3 * correction[out];
        raw[out] = amount(m, col, x);
        if (intervals) {
            double radius = sd * m->calibration[bucket * FIELDS + out];
            raw[FIELDS + out] = amount(m, col, x - radius);
            raw[2 * FIELDS + out] = amount(m, col, x + radius);
        }
    }
    return true;
}

static bool impute(Model *m, const bool *observed, double *raw, bool intervals) {
    const Layout *layout = m->layout;
    int order[JOINT];
    int known = order_columns(layout, observed, order);
    if (!known) return false;
    if (intervals && layout == &masked) {
        memcpy(raw + FIELDS, raw, FIELDS * sizeof *raw);
        memcpy(raw + 2 * FIELDS, raw, FIELDS * sizeof *raw);
    }
    if (known == layout->columns) return true;
    return estimate_missing(m, observed, raw, intervals, order, known);
}

static char *parse_number(char *s, double *value) {
    char *end;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || errno || !valid_number(v)) return NULL;
    if (strspn(s, "0123456789.eE+-") != (size_t)(end - s)) return NULL;
    *value = v;
    return end;
}

static bool parse(char *s, double *values, int n, bool *observed) {
    for (int i = 0; i < n; ++i) {
        char *end;
        s += strspn(s, " \t");
        if (observed) observed[i] = *s != '?';
        if (observed && !observed[i]) {
            values[i] = 0;
            end = s + 1;
        } else {
            end = parse_number(s, &values[i]);
            if (!end) return false;
        }
        s = end + strspn(end, " \t");
        if (i + 1 < n && *s++ != ',') return false;
    }
    return *s == '\0';
}

typedef enum { ENCODE, DECODE, RECONSTRUCT, IMPUTE, INTERVALS } Command;

static bool read_line(int ch, char *line, size_t capacity) {
    size_t len = 0;
    while (ch != EOF && ch != '\n') {
        if (ch == 0 || len == capacity - 1) return false;
        line[len++] = (char)ch;
        ch = getchar();
    }
    if (len && line[len - 1] == '\r') --len;
    line[len] = '\0';
    return !ferror(stdin);
}

static bool transform(Model *m, Command cmd, char *line, double *values) {
    double raw[FIELDS], z[CODE];
    if (cmd == DECODE)
        return parse(line, z, CODE, NULL) && decode(m, z, values);
    if (!parse(line, raw, FIELDS, NULL)) return false;
    if (cmd == ENCODE) return encode(m, raw, values);
    return encode(m, raw, z) && decode(m, z, values);
}

static bool predict_row(Model *m, Command cmd, char *line, double *values) {
    if (cmd == IMPUTE || cmd == INTERVALS) {
        bool observed[HISTORY];
        return parse(line, values, m->layout->inputs, observed)
            && impute(m, observed, values, cmd == INTERVALS);
    }
    return transform(m, cmd, line, values);
}

static bool valid_row(const double *values, int n) {
    for (int i = 0; i < n; ++i)
        if (!valid_number(values[i])) return false;
    return true;
}

static bool write_row(const double *values, int n) {
    for (int i = 0; i < n; ++i)
        if (printf("%.17g%c", values[i], i + 1 == n ? '\n' : ',') < 0) return false;
    return true;
}

static bool read_row(int ch, Model *m, Command cmd, double *values, int n) {
    char line[16384];
    return read_line(ch, line, sizeof line) && predict_row(m, cmd, line, values)
        && valid_row(values, n);
}

static bool process(Model *m, Command cmd) {
    double values[3 * FIELDS];
    int n = cmd == ENCODE ? CODE : cmd == INTERVALS ? 3 * FIELDS : FIELDS;
    size_t rows = 0;
    int ch;
    while ((ch = getchar()) != EOF) {
        ++rows;
        if (!read_row(ch, m, cmd, values, n)) {
            if (!ferror(stdin))
                fprintf(stderr, "Invalid input or numerical overflow on row %zu\n", rows);
            return false;
        }
        if (!write_row(values, n)) return false;
    }
    if (ferror(stdin)) return false;
    if (!rows) fprintf(stderr, "Expected a numeric row on stdin\n");
    return rows > 0;
}

typedef struct {
    const char *name;
    Command command;
    const Layout *layout;
} Mode;

static const Mode *find_mode(const char *name) {
    static const Mode modes[] = {
        {"encode", ENCODE, &autoencoder},
        {"decode", DECODE, &autoencoder},
        {"reconstruct", RECONSTRUCT, &autoencoder},
        {"impute", IMPUTE, &masked},
        {"intervals", INTERVALS, &masked},
        {"forecast", IMPUTE, &forecast},
        {"forecast-intervals", INTERVALS, &forecast},
    };
    for (size_t i = 0; i < sizeof modes / sizeof modes[0]; ++i)
        if (!strcmp(name, modes[i].name)) return &modes[i];
    return NULL;
}

static bool run(FILE *file, const Mode *mode) {
    Model *model = malloc(sizeof *model);
    bool loaded = model && load(file, model, mode->layout);
    if (!model) fprintf(stderr, "Insufficient memory for model\n");
    else if (!loaded) fprintf(stderr, "Invalid or unsupported Ledger model\n");
    bool ok = loaded && process(model, mode->command) && fflush(stdout) == 0;
    free(model);
    return ok;
}

int main(int argc, char **argv) {
    const Mode *mode = argc == 3 ? find_mode(argv[1]) : NULL;
    if (!mode) {
        fprintf(stderr, "Usage: ledger encode|decode|reconstruct model.bin < rows.csv\n"
                        "       ledger impute|intervals masked.bin < rows.csv\n"
                        "       ledger forecast|forecast-intervals forecast.bin < history.csv\n");
        return EXIT_FAILURE;
    }
    FILE *file = fopen(argv[2], "rb");
    if (!file) {
        perror(argv[2]);
        return EXIT_FAILURE;
    }
    bool ok = run(file, mode);
    fclose(file);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
