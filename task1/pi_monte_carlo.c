/* pi_monte_carlo.c
 *
 * Вычисление числа pi методом случайных испытаний 
 */

#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include "my_rand.h"

void Usage(char* prog_name);

int main(int argc, char* argv[]) {
    int    thread_count;           // запрошенное количество потоков
    unsigned long long total;      // общее количество попыток
    unsigned long long hits = 0;   // общее количество попаданий в окружность
    unsigned base_seed = 1;        // seed по умолчанию
    double start, elapsed; // замеры времени

    if (argc < 3) Usage(argv[0]);
    thread_count = (int) strtol(argv[1], NULL, 10);
    total = strtoull(argv[2], NULL, 10);
    if (argc >= 4) base_seed = (unsigned) strtoul(argv[3], NULL, 10);
    if (thread_count < 1 || total < 1) Usage(argv[0]);

    start = omp_get_wtime(); 

    #pragma omp parallel num_threads(thread_count) reduction(+:hits)
    {
        int my_rank = omp_get_thread_num();
        int t = omp_get_num_threads();

        // Распределение попыток между потоками с учётом остатка
        unsigned long long base = total / (unsigned long long) t;
        unsigned long long rem  = total % (unsigned long long) t;
        unsigned long long my_trials = base + ((unsigned long long)my_rank < rem);

        // Собственное состояние генератора у каждого потока
        unsigned seed = base_seed + 1 + (unsigned) my_rank;

        unsigned long long my_hits = 0;
        unsigned long long i;
        for (i = 0; i < my_trials; i++) {
            double x = 2.0 * my_drand(&seed) - 1.0;
            double y = 2.0 * my_drand(&seed) - 1.0;
            if (x * x + y * y <= 1.0) my_hits++;
        }

        // Редуцирование данных
        hits += my_hits;
    }

    elapsed = omp_get_wtime() - start;

    printf("threads=%d trials=%llu hits=%llu pi=%.12f time=%.6f\n",
           thread_count, total, hits, 4.0 * (double) hits / (double) total, elapsed);
    return 0;
}

void Usage(char* prog_name) {
    fprintf(stderr,
            "Ввод: %s <потоки> <попытки> [seed]\n", prog_name);
    exit(1);
}
