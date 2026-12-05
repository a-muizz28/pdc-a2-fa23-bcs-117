#!/bin/bash
set -euo pipefail

IMAGE=amuizz28/fa23-bcs-117-food101
KERNEL=abdulmuizz28/pdc-a2-fa23-bcs-117-train
BATCH_DS=abdulmuizz28/fa23-bcs-117-batch
CKPT_DS=abdulmuizz28/fa23-bcs-117-checkpoint
APP_URL=http://localhost:8000
PORT=8000

wait_ready() {
    for i in $(seq 60); do
        kaggle datasets status "$1" | grep -qx ready && return 0
        sleep 10
    done
    echo "dataset $1 not ready"; exit 1
}

# 1. new batch file in the latest commit?
BATCH=$(git diff --name-only HEAD~1 HEAD -- data/ | grep -E '^data/batch_.*\.csv$' | tail -1 || true)
if [ -z "$BATCH" ]; then
    echo "no new batch in data/, nothing to do"
    exit 0
fi
NAME=$(basename "$BATCH" .csv)
echo "new batch: $BATCH"

rm -rf ds && mkdir ds
cp data/train.txt data/test.txt "$BATCH" ds/
echo "{\"title\": \"fa23-bcs-117-batch\", \"id\": \"$BATCH_DS\"}" > ds/dataset-metadata.json
kaggle datasets version -p ds -m "$NAME (build $BUILD_NUMBER)" -t
wait_ready "$BATCH_DS"

# 2. retrain on Kaggle (T4 x2)
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

# 3. poll, 40 min timeout
sleep 60
for i in $(seq 78); do
    STATUS=$(kaggle kernels status "$KERNEL")
    echo "$(date +%H:%M:%S) $STATUS"
    case "$STATUS" in
        *COMPLETE*) break ;;
        *ERROR*|*CANCEL*) echo "kernel failed"; exit 1 ;;
    esac
    [ "$i" = 78 ] && { echo "timeout after 40 min"; exit 1; }
    sleep 30
done

# 4. download model.pt and metrics.json
rm -rf out
kaggle kernels output "$KERNEL" -p out
python3 - <<EOF
import json
m = json.load(open("out/metrics.json"))
m["model_version"] = "build-$BUILD_NUMBER"
m["trained_on_batch"] = "$NAME"
json.dump(m, open("out/metrics.json", "w"))
print(m)
EOF

# gate
NEW=$(python3 -c 'import json; print(json.load(open("out/metrics.json"))["accuracy"])')
OLD=$(curl -sf --max-time 10 "$APP_URL/accuracy" | python3 -c 'import sys, json; print(json.load(sys.stdin)["accuracy"])' 2>/dev/null || echo 0)
echo "new accuracy: $NEW | running app: $OLD"

if python3 -c "import sys; sys.exit(0 if $NEW > $OLD else 1)"; then
    rm -rf ck && mkdir ck
    cp out/model.pt out/metrics.json ck/
    echo "{\"title\": \"fa23-bcs-117-checkpoint\", \"id\": \"$CKPT_DS\"}" > ck/dataset-metadata.json
    kaggle datasets version -p ck -m "build-$BUILD_NUMBER"

    docker build -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
    echo "$DOCKER_TOKEN" | docker login -u "$DOCKER_USER" --password-stdin
    docker push "$IMAGE:latest"
    docker push "$IMAGE:build-$BUILD_NUMBER"

    docker rm -f food101 || true
    docker run -d --name food101 --restart always -p "$PORT:8000" "$IMAGE:latest"
    echo "model deployed"
else
    echo "model rejected"
fi
