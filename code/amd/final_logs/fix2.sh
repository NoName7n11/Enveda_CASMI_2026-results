#!/bin/bash
C=/shared-docker/casmi
k() { for p in $(pgrep -f "$1"); do tr '\0' ' ' < /proc/$p/cmdline | grep -q "$2" && { echo "kill $p ($2)"; kill $p; }; done; }
k "bash ./queue5b.sh" queue5b
k "06_train_fpnet.py" fpnet_big
k "casmi_tf.denovo_gate" gen_B1.pt
sleep 3
cat > $C/queue5c.sh <<'Q'
#!/bin/bash
C=/shared-docker/casmi; L=$C/logs; S=$L/status
until grep -q "^Q2 DONE" $S 2>/dev/null; do sleep 60; done
bash $C/queue5b.sh
Q
chmod +x $C/queue5c.sh; cd $C && setsid nohup ./queue5c.sh > queue5c.out 2>&1 < /dev/null &
sleep 2; ps -eo cmd | grep -E "06_train|gen_model|denovo_gate|casmi_tf.e2e|queue" | grep -v grep | cut -c1-110
