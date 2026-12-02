/* io.c
 *
 * Быстрое чтение чисел из stdin. Стандартный scanf на десятки
 * миллионов точек работает медленно, поэтому ввод читается
 * большими кусками и разбирается вручную.
 */

#include <stdio.h>
#include <stdlib.h>
#include "io.h"

static char  rbuf[1 << 20];   // буфер на 1 МБ
static size_t rlen = 0, rpos = 0;

static int read_char(void) {
    if (rpos == rlen) {
        rlen = fread(rbuf, 1, sizeof(rbuf), stdin);
        rpos = 0;
        if (rlen == 0) return EOF;
    }
    return rbuf[rpos++];
}

int next_double(double* out) {
    int c;
    char tok[128];
    int n = 0;
    do { c = read_char(); }
    while (c == ' ' || c == '\n' || c == '\t' || c == '\r');
    if (c == EOF) return 0;
    while (c != EOF && c != ' ' && c != '\n' && c != '\t' && c != '\r') {
        if (n < (int) sizeof(tok) - 1) tok[n++] = (char) c;
        c = read_char();
    }
    tok[n] = '\0';
    *out = strtod(tok, NULL);
    return 1;
}
