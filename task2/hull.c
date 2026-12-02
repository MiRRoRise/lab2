#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "hull.h"

// Подмассивы меньше 10000 точек обрабатываются последовательно
#define CUTOFF 10000L

/* Векторное произведение (a-o) x (b-o):
 * > 0 - b левее направленного отрезка o->a (поворот против часовой);
 * < 0 - правее;  0 - точки коллинеарны. */
static double cross(point_t o, point_t a, point_t b) {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

// Сравнение точек: сначала по x, при равных x - по y 
static int cmp_points(const void* pa, const void* pb) {
    const point_t* p = (const point_t*) pa;
    const point_t* q = (const point_t*) pb;
    if (p->x < q->x) return -1;
    if (p->x > q->x) return 1;
    if (p->y < q->y) return -1;
    if (p->y > q->y) return 1;
    return 0;
}

// Слияние двух частей
static void merge_sorted(const point_t* a, long n1,
                         const point_t* b, long n2,
                         point_t* out) {
    long i = 0, j = 0, k = 0;
    while (i < n1 && j < n2) {         
        if (cmp_points(&a[i], &b[j]) <= 0) {
            out[k] = a[i];
            i++;
        } else {
            out[k] = b[j];
            j++;
        }
        k++;
    }
    while (i < n1) out[k++] = a[i++];
    while (j < n2) out[k++] = b[j++];
}

// Функция сортировки
void msort(point_t* a, point_t* tmp, long n) {
    if (n <= CUTOFF) {
        qsort(a, (size_t) n, sizeof(point_t), cmp_points);
        return;
    }
    long m = n / 2; 

    // Создаём задачи для сортировки обеих половин
    #pragma omp task firstprivate(a, tmp, m)
    msort(a, tmp, m);
    #pragma omp task firstprivate(a, tmp, m, n)
    msort(a + m, tmp + m, n - m);
    
    // Ожидание L и R частей для слияния
    #pragma omp taskwait
    merge_sorted(a, m, a + m, n - m, tmp);
    
    // Копирование результата из tmp в a
    memcpy(a, tmp, (size_t) n * sizeof(point_t));
}

// Обработка базовых случаев для 1, 2 или 3 точек.
static point_t* hull_base(const point_t* p, long n, long* out_n) {
    point_t* h = malloc((size_t) n * sizeof(point_t));
    switch (n) {
    case 1:
        h[0] = p[0];
        *out_n = 1;
        break;
    case 2:
        h[0] = p[0]; h[1] = p[1];
        *out_n = 2;
        break;
    default: {   
        double o = cross(p[0], p[1], p[2]);
        int s = (o > 0) - (o < 0);
        switch (s) {
        case 1: // против часовой - порядок уже правильный
            h[0] = p[0]; h[1] = p[1]; h[2] = p[2];
            *out_n = 3;
            break;
        case -1: // по часовой - меняем порядок двух вершин
            h[0] = p[0]; h[1] = p[2]; h[2] = p[1];
            *out_n = 3;
            break;
        default: // 0 - коллинеарны: оболочка - отрезок
            double d01 = (p[1].x-p[0].x)*(p[1].x-p[0].x)
                       + (p[1].y-p[0].y)*(p[1].y-p[0].y);
            double d12 = (p[2].x-p[1].x)*(p[2].x-p[1].x)
                       + (p[2].y-p[1].y)*(p[2].y-p[1].y);
            double d02 = (p[2].x-p[0].x)*(p[2].x-p[0].x)
                       + (p[2].y-p[0].y)*(p[2].y-p[0].y);
            if (d01 >= d12 && d01 >= d02) { h[0] = p[0]; h[1] = p[1]; }
            else if (d12 >= d02)          { h[0] = p[1]; h[1] = p[2]; }
            else                          { h[0] = p[0]; h[1] = p[2]; }
            *out_n = 2;
            break;
        }
        break;
    }
    }
    return h;
}

// Индекс вершины с максимальной координатой x
static long rightmost(point_t* h, long n) {
    long r = 0;
    for (long i = 1; i < n; i++)
        if (h[i].x > h[r].x) r = i;
    return r;
}

// Индекс вершины с минимальной координатой x
static long leftmost(point_t* h, long n) {
    long l = 0;
    for (long i = 1; i < n; i++)
        if (h[i].x < h[l].x) l = i;
    return l;
}

// Слияние оболочек L и R (обе против часовой стрелки) 
static point_t* hull_merge(const point_t* L, long ln,
                           const point_t* R, long rn,
                           long* out_n) {

    // Верхняя опорная (обе оболочки под прямой)
    long r = rightmost((point_t*) R, rn);
    long l = leftmost((point_t*) L, ln);
    int moved;
    do {
        moved = 0;
        while (cross(R[r], L[l], R[(r + 1) % rn]) < 0) { r = (r + 1) % rn; moved = 1; }
        while (cross(R[r], L[l], R[(r - 1 + rn) % rn]) < 0) { r = (r - 1 + rn) % rn; moved = 1; }
        while (cross(R[r], L[l], L[(l + 1) % ln]) < 0) { l = (l + 1) % ln; moved = 1; }
        while (cross(R[r], L[l], L[(l - 1 + ln) % ln]) < 0) { l = (l - 1 + ln) % ln; moved = 1; }
    } while (moved);
    long rtop = r, ltop = l;

    // Нижняя опорная (обе оболочки над прямой): тот же поиск, знаки перевёрнуты
    r = rightmost((point_t*) R, rn);
    l = leftmost((point_t*) L, ln);
    do {
        moved = 0;
        while (cross(R[r], L[l], R[(r + 1) % rn]) > 0) { r = (r + 1) % rn; moved = 1; }
        while (cross(R[r], L[l], R[(r - 1 + rn) % rn]) > 0) { r = (r - 1 + rn) % rn; moved = 1; }
        while (cross(R[r], L[l], L[(l + 1) % ln]) > 0) { l = (l + 1) % ln; moved = 1; }
        while (cross(R[r], L[l], L[(l - 1 + ln) % ln]) > 0) { l = (l - 1 + ln) % ln; moved = 1; }
    } while (moved);
    long rbottom = r, lbottom = l;

    // Сборка
    point_t* res = malloc((size_t) (ln + rn) * sizeof(point_t));
    long cnt = 0;
    long i = rbottom;
    while (1) { res[cnt++] = R[i]; if (i == rtop) break; i = (i + 1) % rn; }
    i = ltop;
    while (1) { res[cnt++] = L[i]; if (i == lbottom) break; i = (i + 1) % ln; }
    *out_n = cnt;
    return res;
}

// Рекурсивное построение оболочки для отсортированных точек
point_t* hull_build(const point_t* p, long n, long* out_n) {
    if (n <= 3) return hull_base(p, n, out_n);

    if (p[0].x == p[n - 1].x) {
        point_t* h = malloc(2 * sizeof(point_t));
        long lo = 0, hi = 0;
        for (long i = 1; i < n; i++) {
            if (p[i].y < p[lo].y) lo = i;
            if (p[i].y > p[hi].y) hi = i;
        }
        h[0] = p[lo]; h[1] = p[hi];
        *out_n = 2;
        return h;
    }

    long m;
    if (p[n / 2 - 1].x == p[n / 2].x) {
        long a = n / 2;
        while (a > 0 && p[a - 1].x == p[n / 2].x) a--;
        long b = n / 2;
        while (b < n - 1 && p[b + 1].x == p[n / 2].x) b++;
        long m1 = a, m2 = b + 1;
        if (m1 == 0) m = m2;
        else if (m2 == n) m = m1;
        else m = (n / 2 - m1 <= m2 - n / 2) ? m1 : m2;
    } else {
        m = n / 2;
    }

    point_t *lh = NULL, *rh = NULL;
    long ln = 0, rn = 0;

    if (n <= CUTOFF) {
        lh = hull_build(p, m, &ln);
        rh = hull_build(p + m, n - m, &rn);
    } else {
        #pragma omp task shared(lh, ln) firstprivate(p, m)    
        lh = hull_build(p, m, &ln);
        #pragma omp task shared(rh, rn) firstprivate(p, m, n)
        rh = hull_build(p + m, n - m, &rn);
        #pragma omp taskwait                                  
    }

    point_t* res = hull_merge(lh, ln, rh, rn, out_n);
    free(lh);
    free(rh);
    return res;
}

// Удаление коллинеарных вершин 
void hull_cleanup(point_t* h, long* n) {
    if (*n <= 2) return;
    point_t* t = malloc((size_t) (*n) * sizeof(point_t));
    long m = 0;
    for (long i = 0; i < *n; i++) {
        point_t a = h[i];
        point_t b = h[(i + 1) % *n];
        point_t c = h[(i + 2) % *n];
        double cr = cross(a, b, c);
        double scale = hypot(b.x - a.x, b.y - a.y) * hypot(c.x - a.x, c.y - a.y);
        if (fabs(cr) > 1e-9 * scale) 
            t[m++] = b;
    }
    if (m == 0) {
        long lo = 0, hi = 0;
        for (long i = 1; i < *n; i++) {
            if (h[i].x < h[lo].x) lo = i;
            if (h[i].x > h[hi].x) hi = i;
        }
        t[0] = h[lo]; t[1] = h[hi]; m = 2;
    }
    memcpy(h, t, (size_t) m * sizeof(point_t));
    free(t);
    *n = m;
}
