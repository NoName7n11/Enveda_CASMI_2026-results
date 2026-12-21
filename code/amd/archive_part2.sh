#!/bin/bash
# part 2 (after queue 17's last gate): E3f, E3g, then everything else (data, code, outputs, logs, scripts) last so logs are final
C=/shared-docker/casmi; S=$C/logs/status
until grep -q "^Q17 DONE" $S; do sleep 60; done
$C/archive.sh e2e-f e2e_f
$C/archive.sh e2e-g e2e_g
mkdir -p $C/scripts && cp $C/*.sh $C/*.log $C/scripts/ 2>/dev/null
$C/archive.sh misc data code v4b scripts $(cd $C && ls -d out out_* logs)
echo "ARCHIVE PART2 DONE" >> $S
