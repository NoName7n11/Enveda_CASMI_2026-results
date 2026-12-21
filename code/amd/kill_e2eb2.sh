#!/bin/bash
# kill only the E2E-B2 trainer (matched by /proc cmdline; never pkill -f from an ssh command line)
for p in /proc/[0-9]*; do c=$(tr "\0" " " < $p/cmdline 2>/dev/null); case "$c" in python3\ -m\ casmi_tf.e2e\ train*e2e_b2*) echo kill ${p#/proc/}; kill ${p#/proc/};; esac; done
