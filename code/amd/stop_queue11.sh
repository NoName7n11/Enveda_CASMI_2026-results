#!/bin/bash
# stop only the queue11.sh bash (its running gate child keeps going); /proc match, never pkill -f over ssh
for p in /proc/[0-9]*; do c=$(tr "\0" " " < $p/cmdline 2>/dev/null); case "$c" in "/bin/bash ./queue11.sh "*|"bash ./queue11.sh "*) echo stop ${p#/proc/}; kill ${p#/proc/};; esac; done
