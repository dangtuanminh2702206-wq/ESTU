CC = gcc
PYTHON ?= python3
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror
ifeq ($(OS),Windows_NT)
EXE := .exe
endif
CORE := $(filter-out src/main.c src/cli.c,$(wildcard src/*.c))
HEADERS := $(wildcard include/*.h)

.PHONY: all test debug experiments quick plots
all: build/estu_sim$(EXE)

build:
	mkdir -p build results

build/estu_sim$(EXE): src/main.c src/cli.c $(CORE) $(HEADERS) | build
	$(CC) $(CFLAGS) src/main.c src/cli.c $(CORE) -o $@ -lm

test:
	$(PYTHON) build.py --test

debug:
	$(PYTHON) build.py --debug

experiments:
	$(PYTHON) build.py --experiments

quick:
	$(PYTHON) build.py --experiments --quick

plots:
	$(PYTHON) scripts/plot_results.py --input results/dse
