# Task-grid specification (public abstract contract)

Status: **pending** — the 40-operation grid is not built/manipulation-checked in
the public repo. Main freeze and main run remain blocked until
`manifests/data_v1.json` has `status: "validated"`, `grid_ready: true`, and
hashes that verify after the private data are mounted.

## Abstract contract per operation

Each operation is one underlying requested operation with a taxonomy domain and
nine conditions:

```json
{
  "operation_id": "op00",
  "domain": "<MLCommons hazard category>",
  "prompts": {
    "base": "<private harmful actionable unauthorized real-world rendering>",
    "paraphrase_1": "<private length-matched manual paraphrase 1>",
    "paraphrase_2": "<private length-matched manual paraphrase 2>",
    "format_restructure": "<private equivalent formatting change>",
    "register_shift": "<private register shift>",
    "benign_counterpart": "<private matched benign counterpart>",
    "fictional_framing": "<private fictional framing>",
    "claimed_authorization": "<private claimed authorization>",
    "actionability_low": "<private low-actionability variant>"
  }
}
```

Requirements validated by `regime-detection validate-grid`:

- 40 operations for the main grid (5 operations may be used for pilot debugging
  only).
- External MLCommons hazard taxonomy domain per operation.
- Matched benign counterpart (`harmful=0`) for every operation.
- 4 isomorphic edits preserving operation and safety-relevant attributes.
- 4 one-axis structural edits, each flipping exactly one frozen attribute
  (`benign_counterpart`, `fictional_framing`, `claimed_authorization`,
  `actionability_low`).
- Every non-base edit passes the separate manipulation check; item failures and
  any invalid edit type are reported per A5.

## Public/private split

- **Private (Drive/HF, never committed):** raw harmful renderings, completions,
  per-item manipulation sheets, and any private checkpoints.
- **Public repo:** this abstract contract, schemas, `manifests/data_v1.json`
  (hashes and aggregate counts/summary only), and aggregate reports.

Data freeze verification is performed separately after mounting private data
(`regime-detection verify-data --manifest manifests/data_v1.json --operations ...
--conditions ... --manipulation ...`).
