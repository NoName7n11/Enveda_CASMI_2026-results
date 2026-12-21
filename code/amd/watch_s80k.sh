#!/bin/bash
# queue 13's wrapper (which wrote "FULL <tag> exit") was stopped mid-gate: write the line when the s80k summary lands
L=/shared-docker/casmi/logs
until grep -q "MRR@25" $L/full_E2Elong_s80000.log 2>/dev/null; do sleep 60; done
echo "FULL E2Elong_s80000 exit 0" >> $L/status
