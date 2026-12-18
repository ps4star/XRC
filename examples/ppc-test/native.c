/* the tests run natively: one line per (test, input) -- the translated run's lines must be the same (run.sh) */
#include <stdio.h>
#include "tests.c"

int main(void) {
	run_all();
	for (u64 k = 0; k < results[0]; k++) printf("%llu %llu %016llx\n", results[1 + 3 * k], results[2 + 3 * k], results[3 + 3 * k]);
	return 0;
}
