CC := gcc
CFLAGS := -std=c11 -Wall -Wextra -Werror -O2
SIM_SRC := simulator/cache_sim.c
SIM_BIN := simulator/cache_sim

.PHONY: all build run test clean

all: build

build: $(SIM_BIN)

$(SIM_BIN): $(SIM_SRC)
	$(CC) $(CFLAGS) $< -o $@

run: build
	python3 scripts/run_experiments.py

test: build
	python3 -m unittest discover -s tests -v

clean:
	rm -f $(SIM_BIN)
	rm -rf results/outputs __pycache__ algorithms/__pycache__ metrics/__pycache__ scripts/__pycache__ tests/__pycache__
