#!/bin/bash
C=/shared-docker/casmi
for p in $(pgrep -f "python3 -m casmi_tf.gen_model"); do
  if tr '\0' ' ' < /proc/$p/cmdline | grep -q "gen_B1.pt"; then echo "kill B1 $p"; kill $p; fi
done
grep -v 'until grep -q "^Q2 DONE"' $C/queue5.sh > $C/queue5b.sh; chmod +x $C/queue5b.sh
cd $C && setsid nohup ./queue5b.sh > queue5b.out 2>&1 < /dev/null &
sleep 30; tail -3 $C/logs/fpnet_big.log; cat $C/logs/status | tail -2
