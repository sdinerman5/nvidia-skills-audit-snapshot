<!-- Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file. -->

# Azure OSMO

## Deployment prerequisites

Use the approved Azure subscription, resource group, and isolated Kubernetes
context. Record the exact OSMO source revision and image digests. Prepare a
change plan for the operator. Keep cluster credentials, database credentials,
Redis and storage keys in the operator's approved secret store.

The Azure PostgreSQL configuration requires encrypted transport. Qualify the
selected OSMO backend and worker clients against a staging instance with TLS
enforced and certificate verification enabled before planning deployment.
When support is absent or unverified, mark Azure OSMO blocked. Do not weaken
the database transport requirement to make a deployment work.

## Read-only verification

Verify the Terraform target and the kubeconfig's actual API server before
querying the cluster. In the reviewed Azure context, use:

```bash
helm status -n osmo-minimal osmo-minimal
kubectl get pods -n osmo-minimal
osmo workflow list --count 5
```

A healthy existing deployment can be reused for the approved workload. Report
any degraded component and prepare a repair plan for review. Scoped operator
approval is required for deployment, credentials changes, and cleanup.
