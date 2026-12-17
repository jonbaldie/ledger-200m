CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wpedantic

ledger: ledger.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $@ $< -lm

.PHONY: check check-complexity
check: ledger check-complexity
	python3 tools/test_complexity.py

check-complexity:
	python3 tools/complexity.py

.PHONY: test-models
test-models: ledger
	sh tests/models.sh
