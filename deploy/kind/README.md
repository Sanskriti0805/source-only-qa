# Run the service on a laptop

The model stays on the laptop's graphics card. A one-node Kubernetes cluster inside Docker
([kind](https://kind.sigs.k8s.io)) runs the API and the two checks. Needs Docker, kind, kubectl,
helm, and the Python environment used for the evaluation (`torch`, `transformers`, `peft`).

```bash
# 1. the model, on the graphics card (leave it running; it listens on this machine only)
python -I serve/model_server.py --model models/Qwen3.5-2B --adapter models/adapter --max-queue 16

# 2. the image for the API and the checks
docker build -f deploy/Dockerfile -t source-only-qa:0.1.0 .

# 3. the cluster; the API is published at http://127.0.0.1:8090
kind create cluster --config deploy/kind/cluster.yaml

# 4. put the image into the cluster's node (no registry needed)
docker save source-only-qa:0.1.0 | docker exec -i source-only-qa-control-plane \
  ctr --namespace=k8s.io images import --digests --snapshotter=overlayfs -

# 5. install, telling it which weights it is meant to be running
SHA=$(sha256sum models/adapter/adapter_model.safetensors | cut -d' ' -f1)
helm install demo deploy/helm/source-only-qa --kube-context kind-source-only-qa \
  --set model.expectedAdapterSha256=$SHA

# 6. ask it something
curl http://127.0.0.1:8090/health
curl -X POST http://127.0.0.1:8090/ask -H "Content-Type: application/json" -d '{
  "lang": "en", "title": "Lease",
  "sentences": ["The rent is EUR 900.", "The tenant is Ana Keller."],
  "question": "Who is the landlord?"}'
```

The checks run by themselves: `/health` every minute, the 60 fixed questions every hour.
A failed job is the alarm; its log has one `ALERT` line saying what is wrong.

```bash
kubectl --context kind-source-only-qa get jobs          # failed jobs are alarms
bash deploy/kind/check-now.sh                           # run the hourly answer check now
python -I serve/loadtest.py --users 10 50 200 --seconds 120
```

`kind delete cluster --name source-only-qa` removes everything in the cluster.

Step 4 is not `kind load docker-image` because that fails with Docker Desktop's image store.

To rebuild the 60 check questions (`serve/canary.jsonl`), run `python -m serve.canary --build`
with the model server up. It asks 90 candidates three different ways and keeps only questions
whose answer never changes, then the image has to be rebuilt.
