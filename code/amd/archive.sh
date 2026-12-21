#!/bin/bash
# AMD wind-down: archive droplet dirs to private Kaggle datasets. Usage: archive.sh <part-name> <dir>... (dirs under /shared-docker/casmi)
# Hardlink staging (cp -al: no extra disk), symlinks recorded in SYMLINKS.txt and removed from the stage, MANIFEST.sha256 per part.
set -uo pipefail
C=/shared-docker/casmi; L=$C/logs; S=$L/status; P=$1; shift
T=/shared-docker/stage/$P; rm -rf $T; mkdir -p $T
for d in "$@"; do cp -al $C/$d $T/$d || { echo "ARCHIVE $P cp $d failed" >> $S; exit 1; }; done
( cd $T && find . -type l -printf '%p -> %l\n' > SYMLINKS.txt && find . -type l -delete && find . -type f ! -name MANIFEST.sha256 -print0 | xargs -0 sha256sum > MANIFEST.sha256 )
echo "ARCHIVE $P staged $(du -sh $T | cut -f1) files $(find $T -type f | wc -l)" >> $S
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-amd-archive-$P', '$T', version_notes='AMD MI300X droplet archive part $P (dirs: $*)')" > $L/upload_archive_$P.log 2>&1
echo "ARCHIVE $P upload exit $?" >> $S
