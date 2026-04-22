## Quick start

### 1. Build and push

```bash
docker build -f k8s/Dockerfile -t YOUR_REGISTRY/vidur-sweep:latest .
docker push YOUR_REGISTRY/vidur-sweep:latest
```

Edit `k8s/baseline-job.yaml`: replace `YOUR_REGISTRY` with your actual registry.
Edit `k8s/pvc.yaml`: replace `storageClassName` with your cluster's RWX storage class.

### 2. Copy existing cache to PVC (saves ~5 min per combo on cold start)

```bash
kubectl apply -f k8s/pvc.yaml

# Spin up a temporary pod to copy cache:
kubectl run cache-init --image=python:3.11-slim --restart=Never \
  --overrides='{"spec":{"volumes":[{"name":"d","persistentVolumeClaim":{"claimName":"vidur-baseline-data"}}],"containers":[{"name":"cache-init","image":"python:3.11-slim","command":["sleep","3600"],"volumeMounts":[{"mountPath":"/data","name":"d"}]}]}}'

kubectl cp ./cache/ cache-init:/data/cache
kubectl delete pod cache-init
```

### 3. Deploy

```bash
kubectl apply -f k8s/baseline-job.yaml
```

### 4. Monitor

```bash
kubectl get jobs vidur-baseline
kubectl get pods -l job-name=vidur-baseline
kubectl logs -l job-name=vidur-baseline --prefix -f
```

### 5. Copy results off

```bash
POD=$(kubectl get pods -l job-name=vidur-baseline -o jsonpath='{.items[0].metadata.name}')
kubectl cp $POD:/data/reports/baseline ./reports/baseline
kubectl cp $POD:/data/cache ./cache
```

### 6. Run final aggregation locally

```bash
python scripts/aggregate_sweep.py --baseline-dir reports/baseline
```

### Expected runtime

- Cold (no cache): ~30-40 min (first QPS per combo trains sklearn models)
- Warm (cache copied): ~5-10 min total (all 24 pods run in parallel)
