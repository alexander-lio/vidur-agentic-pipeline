# Kubernetes PVC Access Guide

## Overview

Two PersistentVolumeClaims exist on the Nautilus cluster under the `ml-pipelines`
namespace. Both use `rook-cephfs` (ReadWriteMany) so multiple pods can access them
simultaneously.

| PVC Name | Size | Purpose |
|----------|------|---------|
| `vidur-baseline-data` | 100Gi | Working storage for simulation jobs (traces, sklearn cache) |
| `vidur-reports-archive` | 200Gi | Permanent archive of all reports, plots, and metrics |

---

## Prerequisites

```bash
# Check you have access
kubectl get pvc -n ml-pipelines

# Expected output:
# NAME                    STATUS   CAPACITY   ACCESS MODES
# vidur-baseline-data     Bound    100Gi      RWX
# vidur-reports-archive   Bound    200Gi      RWX
```

---

## What Is On Each PVC

### `vidur-reports-archive` (the permanent archive)

```
/archive/
├── reports/
│   ├── baseline/              ← 216 simulations, conv workload
│   │   ├── sweep_summary.csv  ← MASTER DATASET (keep this safe)
│   │   ├── saturation_qps.png
│   │   ├── throughput_grid.png
│   │   ├── latency_heatmap.png
│   │   └── {model}/{scheduler}/qps_{X}/
│   │       ├── request_metrics.csv     ← 512 rows per run
│   │       ├── batch_size.csv/png
│   │       ├── request_e2e_time.csv/png
│   │       ├── replica_1_stage_1_busy_time_percent.json
│   │       └── [~26 other Vidur outputs]
│   └── expanded/              ← 648 simulations, 3 workload types
│       ├── cross_workload_comparison.csv  ← MASTER EXPANDED DATASET
│       └── {conv|code|arxiv}/{model}/{scheduler}/qps_{X}/
└── [archive created: ~800MB total]
```

### `vidur-baseline-data` (working PVC)

```
/data/
├── traces/                    ← Input workload trace CSVs
│   ├── splitwise_conv.csv
│   ├── splitwise_code.csv
│   └── arxiv_summarization_stats_llama2_tokenizer_filtered_v2.csv
└── cache/                     ← sklearn prediction tables (auto-rebuilt)
    └── {model}/{scheduler}/   ← Per-combo cache files
        └── *.pkl
```

---

## Accessing the PVC (Reading Files)

The simplest method is a temporary pod that mounts the PVC:

```bash
# Spin up an access pod (exits after 1 hour)
kubectl run pvc-access \
  --image=ubuntu:22.04 \
  --namespace=ml-pipelines \
  --restart=Never \
  --overrides='{
    "spec": {
      "containers": [{
        "name": "pvc-access",
        "image": "ubuntu:22.04",
        "command": ["sleep", "3600"],
        "volumeMounts": [
          {"name": "archive", "mountPath": "/archive"},
          {"name": "data",    "mountPath": "/data"}
        ]
      }],
      "volumes": [
        {"name": "archive", "persistentVolumeClaim": {"claimName": "vidur-reports-archive"}},
        {"name": "data",    "persistentVolumeClaim": {"claimName": "vidur-baseline-data"}}
      ]
    }
  }'

# Wait for pod to start
kubectl wait pod/pvc-access -n ml-pipelines --for=condition=Ready --timeout=60s

# List what's on the archive PVC
kubectl exec -n ml-pipelines pvc-access -- ls /archive/reports/

# Check master dataset
kubectl exec -n ml-pipelines pvc-access -- wc -l /archive/reports/baseline/sweep_summary.csv

# Cleanup when done
kubectl delete pod pvc-access -n ml-pipelines
```

---

## Copying Files Off the PVC (to your laptop)

### Copy the master datasets (small, fast)
```bash
kubectl cp ml-pipelines/pvc-access:/archive/reports/baseline/sweep_summary.csv \
  ./reports/baseline/sweep_summary.csv

kubectl cp ml-pipelines/pvc-access:/archive/reports/expanded/cross_workload_comparison.csv \
  ./reports/expanded/cross_workload_comparison.csv
```

### Copy all analysis outputs
```bash
kubectl exec -n ml-pipelines pvc-access -- \
  tar czf /tmp/analysis.tar.gz -C /archive/reports analysis/

kubectl cp ml-pipelines/pvc-access:/tmp/analysis.tar.gz ./analysis.tar.gz
tar xzf analysis.tar.gz
```

### Copy an entire model's baseline results
```bash
kubectl exec -n ml-pipelines pvc-access -- \
  tar czf /tmp/llama3-8b.tar.gz -C /archive/reports/baseline llama3-8b/

kubectl cp ml-pipelines/pvc-access:/tmp/llama3-8b.tar.gz ./llama3-8b.tar.gz
tar xzf llama3-8b.tar.gz
```

### Copy everything (slow, ~800MB)
```bash
kubectl exec -n ml-pipelines pvc-access -- \
  tar czf /tmp/all_reports.tar.gz -C /archive reports/

kubectl cp ml-pipelines/pvc-access:/tmp/all_reports.tar.gz ./all_reports.tar.gz \
  --request-timeout=3600s
tar xzf all_reports.tar.gz
```

---

## Uploading New Results to the Archive PVC

After a new sweep job completes, the job itself writes to `/data/` on
`vidur-baseline-data`. To archive those results:

```bash
# From inside a job pod, or a new access pod that mounts both PVCs:
tar czf - -C /data/reports . | tar xzf - -C /archive/reports/
```

Or add an archival step at the end of the sweep script:
```bash
cp -r $REPORT_ROOT/* /archive/reports/
```

---

## Launching a New Sweep Job

Always check what's already done before launching:

```bash
# List completed model/scheduler combos
kubectl exec -n ml-pipelines pvc-access -- \
  find /archive/reports/baseline -name "sweep_summary.csv" -maxdepth 3

# Re-apply the job definition (idempotent — skips already-complete combos)
kubectl apply -f k8s/baseline-job.yaml
```

Job design notes:
- Jobs are Kubernetes `IndexedJob` with `completionMode: Indexed`
- Each pod is assigned one model × scheduler combo via `JOB_COMPLETION_INDEX`
- Idempotency: a combo is skipped if `qps_{X}/request_metrics.csv` AND a non-empty
  `qps_{X}/plots/` directory both exist
- OOM protection: 70B models use TP=2, 72B use TP=4, to fit within simulator memory
- Memory limits: `requests: 32Gi`, `limits: 64Gi` per pod

---

## Checking Quota and Cluster State

```bash
# Check your namespace resource quota
kubectl describe resourcequota -n ml-pipelines

# Check active/pending jobs
kubectl get jobs -n ml-pipelines

# Check pod status
kubectl get pods -n ml-pipelines

# Tail logs from an active job pod
kubectl logs -n ml-pipelines -l job-name=vidur-baseline-sweep -f --tail=50

# Check storage usage on the PVC (requires an access pod)
kubectl exec -n ml-pipelines pvc-access -- df -h /archive /data
```

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| Pod stuck in `Pending` | Resource quota exceeded or Kueue backlog | `kubectl describe pod <name> -n ml-pipelines` to see reason |
| `connection refused` on job creation | Kueue admission webhook down | Wait and retry; this is a cluster-side outage |
| Pod `OOMKilled` | Model too large for memory limit | Increase `limits.memory` in job yaml; ensure TP size is set correctly |
| "Not enough memory to store even a single request" | Vidur config issue — wrong TP size | Set `--replica_config_tensor_parallel_size 2` for 70B models |
| Plots missing / all NaN for gpu_busy_pct | kaleido/chromium not in Docker image | Rebuild image with `plotly kaleido chromium` in Dockerfile |
| `Your pods resources utilization is too low` | Nautilus policy: pod not using enough CPU/GPU | Ensure the simulation actually starts before Nautilus polls it |
| Corrupt sklearn cache | Multiple pods wrote to same cache path | Cache is now per-model/scheduler: `$DATA_ROOT/cache/${MODEL}/${SCHEDULER}` |
