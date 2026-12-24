### Inkling 2 Mini: one compiled program for every prompt length

- `DARKBLOOM_INKLING2_PREP_ANY_LENGTH=1` (off by default): the kernel that prepares a prompt's attention projections reads the number of rows and requests from its input's shape for steps of more than 8 rows. Both were compiled in, so the first prompt of each new length waited for its own compile (about 130 ms on an M5 Ultra). Steps of up to 8 rows, decode among them, keep their kernels as they were. Outputs have the same bits.
