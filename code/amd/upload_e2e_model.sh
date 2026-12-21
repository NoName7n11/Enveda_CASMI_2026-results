#!/bin/bash
# E2E model dataset for the G31 build: E3e s200k checkpoint (best full gate, MRR 0.1651) + e2e.py as casmi_tf_e2e.py
C=/shared-docker/casmi; L=$C/logs; O=$C/out_e2emodel; mkdir -p $O
cp $C/e2e_xl/e2e_xl_s200000.pt $O/ && cp $C/code/casmi_tf/e2e.py $O/casmi_tf_e2e.py && ( cd $O && sha256sum e2e_xl_s200000.pt casmi_tf_e2e.py ) > $O/SHA256SUMS
export KAGGLE_API_TOKEN="$(cat /root/.kaggle/access_token)"   # host only; never echoed
/root/kgl/bin/python -c "import kagglehub; kagglehub.dataset_upload('noname7n11/casmi26-e2e-model', '$O', version_notes='E3e s200k E2E spectrum->structure model + e2e.py (AMD MI300X)')" > $L/upload_e2emodel.log 2>&1
echo "E2EMODEL upload exit $?" >> $L/status
