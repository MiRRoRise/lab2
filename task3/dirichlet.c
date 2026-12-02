#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DEFAULT_BLOCK_SIZE 16
#define DEFAULT_TOLERANCE 1e-8
#define DEFAULT_MAX_ITER 100000
#define BOUNDARY_TEMP 20.0
#define SOURCE_AMPLITUDE 100.0
#define OUTPUT_FILE "temperature.csv"

static size_t index_of(int i, int j, int width) {
    return (size_t)i * (size_t)width + (size_t)j;
}

static double source(double x, double y) {
    return -SOURCE_AMPLITUDE * sin(M_PI * x) * sin(M_PI * y);
}

static double exact_solution(double x, double y) {
    return BOUNDARY_TEMP + SOURCE_AMPLITUDE / (2.0 * M_PI * M_PI)
           * sin(M_PI * x) * sin(M_PI * y);
}

static int write_csv(const char *filename, const double *u, int intervals,
                     double h, int width) {
    FILE *file = fopen(filename, "w");
    if (file == NULL) {
        fprintf(stderr, "Cannot open %s: %s\n", filename, strerror(errno));
        return -1;
    }

    fprintf(file, "i,j,x,y,temperature,exact,abs_error\n");
    for (int i = 0; i <= intervals; ++i) {
        for (int j = 0; j <= intervals; ++j) {
            double x = i * h;
            double y = j * h;
            double exact = exact_solution(x, y);
            double value = u[index_of(i, j, width)];
            fprintf(file, "%d,%d,%.10f,%.10f,%.12f,%.12f,%.12e\n",
                    i, j, x, y, value, exact, fabs(value - exact));
        }
    }

    if (fclose(file) != 0) {
        fprintf(stderr, "Cannot close %s\n", filename);
        return -1;
    }
    return 0;
}

static void usage(const char *program) {
    fprintf(stderr,
            "Usage: %s <grid_intervals> <threads> [block_size] [tolerance] [max_iter]\n"
            "Example: %s 256 4 16 1e-8 100000\n",
            program, program);
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 6) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    int intervals = atoi(argv[1]);
    int thread_count = atoi(argv[2]);
    int block_size = (argc >= 4) ? atoi(argv[3]) : DEFAULT_BLOCK_SIZE;
    double tolerance = (argc >= 5) ? strtod(argv[4], NULL) : DEFAULT_TOLERANCE;
    int max_iter = (argc >= 6) ? atoi(argv[5]) : DEFAULT_MAX_ITER;

    if (intervals < 2 || thread_count < 1 || block_size < 1 ||
        tolerance <= 0.0 || max_iter < 1) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    const int width = intervals + 1;
    const int interior = intervals - 1;
    const int blocks_x = (interior + block_size - 1) / block_size;
    const int blocks_y = blocks_x;
    const double h = 1.0 / (double)intervals;
    const double h2 = h * h;
    const size_t cells = (size_t)width * (size_t)width;

    double *u = (double *)malloc(cells * sizeof(*u));
    double *f = (double *)calloc(cells, sizeof(*f));
    if (u == NULL || f == NULL) {
        fprintf(stderr, "Cannot allocate grid memory\n");
        free(u);
        free(f);
        return EXIT_FAILURE;
    }

    for (size_t k = 0; k < cells; ++k) {
        u[k] = BOUNDARY_TEMP;
    }

    for (int i = 1; i < intervals; ++i) {
        for (int j = 1; j < intervals; ++j) {
            double x = i * h;
            double y = j * h;
            f[index_of(i, j, width)] = source(x, y);
        }
    }

    int iteration = 0;
    int done = 0;
    double max_delta = 0.0;
    double start_time = 0.0;
    double finish_time = 0.0;

    #pragma omp parallel num_threads(thread_count) default(none) \
        shared(u, f, intervals, width, block_size, blocks_x, blocks_y, h2, \
               tolerance, max_iter, iteration, done, max_delta, start_time, finish_time)
    {
        #pragma omp barrier
        #pragma omp single
        start_time = omp_get_wtime();

        double local_max_delta = 0.0;

        while (!done) {
            local_max_delta = 0.0;

            for (int wave = 0; wave < blocks_x + blocks_y - 1; ++wave) {
                int first_block_i = wave - (blocks_y - 1);
                if (first_block_i < 0) first_block_i = 0;
                int last_block_i = wave;
                if (last_block_i >= blocks_x) last_block_i = blocks_x - 1;

                #pragma omp for schedule(static)
                for (int block_i = first_block_i;
                     block_i <= last_block_i; ++block_i) {
                    int block_j = wave - block_i;

                    int i_begin = block_i * block_size + 1;
                    int i_end = i_begin + block_size - 1;
                    int j_begin = block_j * block_size + 1;
                    int j_end = j_begin + block_size - 1;
                    if (i_end >= intervals) i_end = intervals - 1;
                    if (j_end >= intervals) j_end = intervals - 1;

                    for (int i = i_begin; i <= i_end; ++i) {
                        for (int j = j_begin; j <= j_end; ++j) {
                            size_t k = index_of(i, j, width);
                            double old_value = u[k];
                            double new_value = 0.25 * (
                                u[k - (size_t)width] + u[k + (size_t)width] +
                                u[k - 1] + u[k + 1] - h2 * f[k]);
                            double delta = fabs(new_value - old_value);
                            u[k] = new_value;
                            if (delta > local_max_delta) {
                                local_max_delta = delta;
                            }
                        }
                    }
                }
            }

            #pragma omp critical
            {
                if (local_max_delta > max_delta) {
                    max_delta = local_max_delta;
                }
            }

            #pragma omp barrier
            #pragma omp single
            {
                ++iteration;
                done = (max_delta < tolerance || iteration >= max_iter);
                if (!done) {
                    max_delta = 0.0;
                }
            }
        }

        #pragma omp barrier
        #pragma omp single
        finish_time = omp_get_wtime();
    }

    double max_error = 0.0;
    double sum_sq_error = 0.0;
    size_t error_count = 0;
    for (int i = 1; i < intervals; ++i) {
        for (int j = 1; j < intervals; ++j) {
            double x = i * h;
            double y = j * h;
            double error = fabs(u[index_of(i, j, width)] - exact_solution(x, y));
            if (error > max_error) max_error = error;
            sum_sq_error += error * error;
            ++error_count;
        }
    }
    double rmse = (error_count > 0) ? sqrt(sum_sq_error / (double)error_count) : 0.0;

    if (write_csv(OUTPUT_FILE, u, intervals, h, width) != 0) {
        free(u);
        free(f);
        return EXIT_FAILURE;
    }

    printf("grid_intervals=%d, block_size=%d, threads=%d\n",
           intervals, block_size, thread_count);
    printf("iterations=%d, max_delta=%.6e, converged=%s\n",
           iteration, max_delta, (max_delta < tolerance) ? "yes" : "no");
    printf("elapsed_seconds=%.6f\n", finish_time - start_time);
    printf("max_error=%.6e, rmse=%.6e\n", max_error, rmse);
    printf("output=%s\n", OUTPUT_FILE);

    free(u);
    free(f);
    return EXIT_SUCCESS;
}
