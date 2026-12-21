#!/bin/bash
for p in /proc/[0-9]*; do c=$(tr "\0" " " < $p/cmdline 2>/dev/null); case "$c" in *"./queue19_final.sh "*) echo stop ${p#/proc/}; kill ${p#/proc/};; esac; done
