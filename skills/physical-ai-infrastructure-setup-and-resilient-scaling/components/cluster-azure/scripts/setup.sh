#!/usr/bin/env bash
# Modification notice: This unofficial security-remediation derivative differs from the NVIDIA upstream file.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Post-deploy AKS setup: GPU Operator + RWX default StorageClass via helmfile.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DIR="$SCRIPT_DIR"

"${SCRIPT_DIR}/preflight.sh"

# Require a dedicated, reviewed operator context; never rewrite network access.
: "${KUBECONFIG:?Set KUBECONFIG to the dedicated reviewed AKS context}"
[[ -f "$KUBECONFIG" ]] || { echo "ERROR: KUBECONFIG must name a single existing file" >&2; exit 1; }
CLUSTER=$(terraform -chdir="$TF_DIR" output -raw aks_name 2>/dev/null)
CURRENT_CONTEXT=$(kubectl config current-context)
[[ -n "$CLUSTER" && "$CURRENT_CONTEXT" == "$CLUSTER" ]] || {
  echo "ERROR: kubeconfig context differs from the reviewed AKS deployment" >&2
  exit 1
}

RG=$(terraform -chdir="$TF_DIR" output -raw resource_group 2>/dev/null)
[[ -n "$RG" ]] || { echo "ERROR: resource group is missing from the reviewed Terraform state" >&2; exit 1; }
PUBLIC_HOST=$(az aks show -g "$RG" -n "$CLUSTER" --query fqdn -o tsv)
PRIVATE_HOST=$(az aks show -g "$RG" -n "$CLUSTER" --query privateFqdn -o tsv)
API_SERVER=$(kubectl config view --minify -o jsonpath='{.clusters[0].cluster.server}')
VALID_ENDPOINT=false
for HOSTNAME_EXPECTED in "$PUBLIC_HOST" "$PRIVATE_HOST"; do
  if [[ -n "$HOSTNAME_EXPECTED" ]] &&
     [[ "$API_SERVER" == "https://$HOSTNAME_EXPECTED" || "$API_SERVER" == "https://$HOSTNAME_EXPECTED:443" ]]; then
    VALID_ENDPOINT=true
    break
  fi
done
[[ "$VALID_ENDPOINT" == true ]] || {
  echo "ERROR: kubeconfig server does not match the reviewed AKS resource" >&2
  exit 1
}

# Sanity: API reachable before running helmfile (fail fast, not 10-min hang)
kubectl cluster-info --request-timeout=15s >/dev/null || {
  echo "ERROR: cannot reach AKS API for the supplied context. Review network access separately."
  exit 1
}

echo "==> Ensure default StorageClass is RWX-capable (NFS + nconnect=4)"
# NIM multi-node needs RWX:
#   https://docs.nvidia.com/nim-operator/latest/multi-node.html
# NFS over Azure Files Premium with nconnect=4 is the fastest RWX option on
# this cluster's kernel (5.15 — too old for SMB Multichannel, which needs
# Ubuntu 22.04 kernel 6.8.0-1044+ per
#   https://learn.microsoft.com/en-us/azure/storage/files/smb-performance
# ). Shares are dynamically provisioned INSIDE the TF-managed Premium
# FileStorage SA (main.tf → azurerm_storage_account.nfs); no SA auto-
# creation, so `terraform destroy` cleans up end-to-end. See
# storage-class-nfs.yaml for driver parameter reference.
export NFS_RESOURCE_GROUP="$RG"
NFS_STORAGE_ACCOUNT=$(terraform -chdir="$TF_DIR" output -raw nfs_storage_account 2>/dev/null)
[[ -n "$NFS_STORAGE_ACCOUNT" ]] || { echo "ERROR: nfs_storage_account TF output missing — run terraform apply"; exit 1; }
export NFS_STORAGE_ACCOUNT
envsubst < "$SCRIPT_DIR/storage-class-nfs.yaml" | kubectl apply -f -

DESIRED_DEFAULT_SC="azurefile-nfs-premium"
CURRENT_DEFAULT_SC=$(kubectl get sc -o jsonpath='{.items[?(@.metadata.annotations.storageclass\.kubernetes\.io/is-default-class=="true")].metadata.name}')
if [[ "$CURRENT_DEFAULT_SC" != "$DESIRED_DEFAULT_SC" ]]; then
  echo "    current default: ${CURRENT_DEFAULT_SC:-<none>} -> ${DESIRED_DEFAULT_SC}"
  # Demote every currently-defaulted SC (there can only be one by convention,
  # but be defensive).
  for sc in $(kubectl get sc -o jsonpath='{.items[?(@.metadata.annotations.storageclass\.kubernetes\.io/is-default-class=="true")].metadata.name}'); do
    [[ "$sc" == "$DESIRED_DEFAULT_SC" ]] && continue
    kubectl annotate sc "$sc" storageclass.kubernetes.io/is-default-class- --overwrite
  done
  kubectl annotate sc "$DESIRED_DEFAULT_SC" storageclass.kubernetes.io/is-default-class=true --overwrite
else
  echo "    default already $DESIRED_DEFAULT_SC"
fi

echo "==> helmfile sync"
helmfile -f "$SCRIPT_DIR/helmfile.yaml" sync

echo "==> Verify"
kubectl get pods -n gpu-operator --no-headers
echo "---"
kubectl get nodes -o wide
