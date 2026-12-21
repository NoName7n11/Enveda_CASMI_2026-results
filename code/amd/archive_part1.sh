#!/bin/bash
# part 1 (finished dirs), one upload at a time
C=/shared-docker/casmi
$C/archive.sh e2e-early e2e e2e_b2 e2e_lo
$C/archive.sh e2e-long e2e_long
$C/archive.sh e2e-xl e2e_xl
$C/archive.sh fpnet fpa out_fp out_fpbig
