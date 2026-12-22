# Linux & OpenShift runbook

These are example commands for a local or explicitly authorized lab environment, not production operations.

## Container build and local smoke test

```bash
podman build -t support-intelligence-lab:1.0 -f Containerfile .
podman run --rm -p 8080:8080 support-intelligence-lab:1.0
curl http://localhost:8080/health
```

Docker is an equivalent local alternative if installed.

## Kubernetes / OpenShift

Publish your built image to an authorized registry (e.g., Quay or GHCR), then replace the placeholder image in `kubernetes.yaml`. Use a dedicated namespace and avoid exposing the demo API to the public without an authentication layer.

```bash
oc new-project support-intelligence-demo
oc apply -f deploy/kubernetes.yaml
oc rollout status deployment/support-intelligence-lab
oc get pods
oc describe deployment support-intelligence-lab
oc logs deployment/support-intelligence-lab
oc port-forward service/support-intelligence-lab 8080:8080
```

Then visit http://localhost:8080/docs. The optional `openshift-route.yaml` should be applied only when a public or organization-accessible route is intended and appropriately protected. For the Kubernetes equivalent, use kubectl rather than oc.

## Troubleshooting and responsible workflow

| Symptom | Read-only check | Next action |
|---|---|---|
| Pending pod | `oc describe pod <pod>` | Review quota and scheduling events |
| ImagePullBackOff | `oc describe pod <pod>` | Confirm registry/image reference; do not disclose credentials |
| Resource pressure | `oc top pod <pod>` | Review metrics and limits with owner |
| RHEL filesystem pressure | `df -h`, `df -i` | Review retention with owner |
| Service not ready | `curl http://localhost:8080/health` | Inspect logs and recent deployment |

A model can suggest evidence to gather, not automatically restart, delete, or change infrastructure. Escalate uncertain results. Do not paste real customer logs into this demo.

Container and cluster files are examples; these require validation on the user's actual cluster. The API demo is intentionally unauthenticated for local use.
