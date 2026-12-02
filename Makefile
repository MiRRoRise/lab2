CC = gcc
CFLAGS = -O2 -Wall -Wextra -std=c11 -fopenmp
LDLIBS = -lm

.PHONY: all clean

all: pi_monte_carlo convex_hull dirichlet option

pi_monte_carlo: task1/pi_monte_carlo.c task1/my_rand.c task1/my_rand.h
	$(CC) $(CFLAGS) task1/pi_monte_carlo.c task1/my_rand.c -o $@ $(LDLIBS)

convex_hull: task2/convex_hull.c task2/hull.c task2/hull.h task2/io.c task2/io.h
	$(CC) $(CFLAGS) task2/convex_hull.c task2/hull.c task2/io.c -o $@ $(LDLIBS)

dirichlet: task3/dirichlet.c
	$(CC) $(CFLAGS) task3/dirichlet.c -o $@ $(LDLIBS)

option: task4/option.c
	$(CC) $(CFLAGS) task4/option.c -o $@ $(LDLIBS)

clean:
	rm -f pi_monte_carlo convex_hull dirichlet option temperature.csv