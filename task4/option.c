#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MCG59_MODULUS (UINT64_C(1) << 59)
#define MCG59_MASK (MCG59_MODULUS - UINT64_C(1))
#define MCG59_MULTIPLIER UINT64_C(302875106592253) 
#define MCG59_SEED UINT64_C(123456789)            
#define DEFAULT_REPEATS 5

typedef struct {
    double s0;
    double strike;
    double rate;
    double sigma;
    double maturity;
} Market;

static double normal_cdf(double x) {
    return 0.5 * erfc(-x / sqrt(2.0));
}

static double black_scholes_call(const Market *market) {
    double sigma_sqrt_t = market->sigma * sqrt(market->maturity);
    double d1 = (log(market->s0 / market->strike) +
                 (market->rate + 0.5 * market->sigma * market->sigma) * market->maturity) /
                sigma_sqrt_t;
    double d2 = d1 - sigma_sqrt_t;
    return market->s0 * normal_cdf(d1) -
           market->strike * exp(-market->rate * market->maturity) * normal_cdf(d2);
}

static double inverse_normal_cdf(double p) {
    static const double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };

    const double low = 0.02425;
    const double high = 1.0 - low;

    if (p <= 0.0) p = 0x1.0p-53;
    if (p >= 1.0) p = 1.0 - 0x1.0p-53;

    if (p < low) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q +
                  c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }

    if (p <= high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r +
                  a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r +
                  b[4]) * r + 1.0);
    }

    double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q +
               c[4]) * q + c[5]) /
             ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

static double uint64_to_open_unit(uint64_t value) {
    return ((double)(value >> 12) + 0.5) * 0x1.0p-52;
}

static double uint59_to_open_unit(uint64_t value) {
    return ((double)(value >> 7) + 0.5) * 0x1.0p-52;
}

static void generate_mcg59_normals(double *z, size_t n) {
    uint64_t state = MCG59_SEED & MCG59_MASK;
    if (state == 0) state = 1;
    if ((state & UINT64_C(1)) == 0) ++state;

    for (size_t i = 0; i < n; ++i) {
        state = (uint64_t)(((__uint128_t)MCG59_MULTIPLIER * state) & MCG59_MASK);
        double u = uint59_to_open_unit(state);
        z[i] = inverse_normal_cdf(u);
    }
}

static void generate_sobol1d_normals(double *z, size_t n) {
    uint64_t state = 0;

    for (size_t i = 0; i < n; ++i) {
        unsigned bit = (unsigned)__builtin_ctzll((unsigned long long)(i + 1));
        state ^= UINT64_C(1) << (63U - bit);
        double u = uint64_to_open_unit(state);
        z[i] = inverse_normal_cdf(u);
    }
}

static double option_payoff(double z, const Market *market) {
    double terminal_stock = market->s0 * exp(
        (market->rate - 0.5 * market->sigma * market->sigma) * market->maturity +
        market->sigma * sqrt(market->maturity) * z);
    return exp(-market->rate * market->maturity) *
           fmax(terminal_stock - market->strike, 0.0);
}

static double monte_carlo_price(const double *z, size_t n, int threads,
                                const Market *market, double *elapsed_seconds) {
    double sum = 0.0;
    double start = omp_get_wtime();

    #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:sum)
    for (long long i = 0; i < (long long)n; ++i) {
        sum += option_payoff(z[i], market);
    }

    *elapsed_seconds = omp_get_wtime() - start;
    return sum / (double)n;
}

static int parse_double(const char *text, double *value) {
    char *end = NULL;
    errno = 0;
    *value = strtod(text, &end);
    return errno == 0 && end != text && *end == '\0' && isfinite(*value);
}

static void usage(const char *program) {
    fprintf(stderr,
            "Usage: %s <S0> <K> <r> <sigma> <T> <samples_N> <threads> <mcg59|sobol> [repeats]\n"
            "Example: %s 100 100 0.05 0.2 1 1000000 4 sobol 5\n",
            program, program);
}

int main(int argc, char **argv) {
    if (argc < 9 || argc > 10) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    Market market;
    if (!parse_double(argv[1], &market.s0) ||
        !parse_double(argv[2], &market.strike) ||
        !parse_double(argv[3], &market.rate) ||
        !parse_double(argv[4], &market.sigma) ||
        !parse_double(argv[5], &market.maturity) ||
        market.s0 <= 0.0 || market.strike <= 0.0 ||
        market.sigma <= 0.0 || market.maturity <= 0.0) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    char *end_n = NULL;
    errno = 0;
    unsigned long long parsed_n = strtoull(argv[6], &end_n, 10);
    if (errno != 0 || end_n == argv[6] || *end_n != '\0' || parsed_n == 0 ||
        parsed_n > (unsigned long long)LLONG_MAX ||
        parsed_n > (unsigned long long)(SIZE_MAX / sizeof(double))) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }
    size_t n = (size_t)parsed_n;

    int threads = atoi(argv[7]);
    int repeats = (argc == 10) ? atoi(argv[9]) : DEFAULT_REPEATS;
    if (threads < 1 || repeats < 1) {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    int use_sobol = 0;
    if (strcmp(argv[8], "mcg59") == 0) {
        use_sobol = 0;
    } else if (strcmp(argv[8], "sobol") == 0) {
        use_sobol = 1;
    } else {
        usage(argv[0]);
        return EXIT_FAILURE;
    }

    double *z = (double *)malloc(n * sizeof(*z));
    if (z == NULL) {
        fprintf(stderr, "Cannot allocate sample array: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    double rng_start = omp_get_wtime();
    if (use_sobol) {
        generate_sobol1d_normals(z, n);
    } else {
        generate_mcg59_normals(z, n);
    }
    double rng_seconds = omp_get_wtime() - rng_start;

    double baseline_seconds = 0.0;
    double baseline_price = 0.0;
    for (int r = 0; r < repeats; ++r) {
        double elapsed = 0.0;
        baseline_price = monte_carlo_price(z, n, 1, &market, &elapsed);
        baseline_seconds += elapsed;
    }
    baseline_seconds /= (double)repeats;

    double parallel_price = baseline_price;
    double parallel_seconds = baseline_seconds;
    if (threads != 1) {
        parallel_seconds = 0.0;
        for (int r = 0; r < repeats; ++r) {
            double elapsed = 0.0;
            parallel_price = monte_carlo_price(z, n, threads, &market, &elapsed);
            parallel_seconds += elapsed;
        }
        parallel_seconds /= (double)repeats;
    }

    double analytical_price = black_scholes_call(&market);
    double abs_error = fabs(parallel_price - analytical_price);
    double rel_error = (analytical_price != 0.0)
                       ? abs_error / fabs(analytical_price) : 0.0;
    double speedup = (parallel_seconds > 0.0)
                     ? baseline_seconds / parallel_seconds : 0.0;
    double efficiency = speedup / (double)threads;
    double total_seconds = rng_seconds + parallel_seconds;

    printf("S0,K,r,sigma,T,generator,N,threads,analytic,mc_price,abs_error,"
           "rel_error,rng_seconds,eval_1_thread_seconds,eval_parallel_seconds,"
           "total_seconds,speedup,efficiency\n");
    printf("%.6f,%.6f,%.6f,%.6f,%.6f,%s,%zu,%d,%.12f,%.12f,%.6e,%.6e,"
           "%.6f,%.6f,%.6f,%.6f,%.4f,%.4f\n",
           market.s0, market.strike, market.rate, market.sigma, market.maturity,
           use_sobol ? "sobol1d" : "mcg59", n, threads,
           analytical_price, parallel_price, abs_error, rel_error,
           rng_seconds, baseline_seconds, parallel_seconds,
           total_seconds, speedup, efficiency);

    free(z);
    return EXIT_SUCCESS;
}
