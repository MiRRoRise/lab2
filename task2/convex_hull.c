/* convex_hull.c
 *
 * Параллельное построение выпуклой оболочки точек на плоскости
 * алгоритмом Препараты–Хонга. Разбор ввода — в io.c, алгоритм — в hull.c.
 *
 * Ввод  (stdin):  N, затем N строк "x y".
 * Вывод (stdout): количество вершин оболочки, затем по одной паре
 *                 координат на строку.
 */

#include <stdio.h>
#include <stdlib.h>
#include "io.h"
#include "hull.h"
#include <omp.h>

int main(void) {
    double dn;
    if (!next_double(&dn)) {
        fprintf(stderr, "Не удалось прочитать N\n");
        return 1;
    }
    long n = (long) dn;
    if (n < 1) {
        fprintf(stderr, "N должно быть натуральным числом\n");
        return 1;
    }

    point_t* pts = malloc((size_t) n * sizeof(point_t));
    if (pts == NULL) {
        fprintf(stderr, "Не хватило памяти под %ld точек\n", n);
        return 1;
    }
    for (long i = 0; i < n; i++) {
        double x, y;
        if (!next_double(&x) || !next_double(&y)) {
            fprintf(stderr, "Не хватает координат (ожидалось %ld точек)\n", n);
            free(pts);
            return 1;
        }
        pts[i].x = x; pts[i].y = y;
    }

    double start = omp_get_wtime();

    // Параллельная сортировка по (x, y)
    point_t* tmp = malloc((size_t) n * sizeof(point_t));
    #pragma omp parallel
    {
        #pragma omp single
        msort(pts, tmp, n);
    }
    free(tmp);

    // Построение оболочки
    long hn = 0;
    point_t* hull = NULL;
    #pragma omp parallel
    {
        #pragma omp single
        hull = hull_build(pts, n, &hn);
    }
    free(pts);

    hull_cleanup(hull, &hn);

    double finish = omp_get_wtime();
    fprintf(stderr, "elapsed_seconds=%.6f\n", finish - start);

    printf("%ld\n", hn);
    for (long i = 0; i < hn; i++)
        printf("%.17g %.17g\n", hull[i].x, hull[i].y);

    free(hull);
    return 0;
}
