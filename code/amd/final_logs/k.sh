for p in $(pgrep -f "python3 -m casmi_tf.e2e"); do kill $p; done; sleep 2; pgrep -fc "python3 -m casmi_tf.e2e" || true
