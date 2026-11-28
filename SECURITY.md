# Security of local audits

The toolkit reads loss and group CSVs and JSON manifests or metrics. It writes local artifacts and renders HTML without network access. Use a dedicated output directory and keep raw losses, sample IDs, checkpoints, and identifying metadata within the audit team. Review the manifest before sharing a report because it preserves provenance text supplied by the caller.

Compare and verify keep aligned exports and ROC points in memory. Apply file size, process memory, and execution limits before accepting untrusted inputs in a service. Choose a bootstrap budget appropriate to the input size.

An audit fingerprint matches normalized inputs against a trusted copy of a result. Preserve the result and its lineage in trusted storage. The release wheel attestation covers the build of the package. A claim about training or data removal requires evidence from the model workflow.

The dependency advisory workflow scans the seven pinned demonstration dependencies. Review the dependencies of optional experiments separately, including the PyTorch build used on the target platform.

For a shared deployment or maintained fork, use a branch ruleset to require passing checks before changes reach the default branch. Use an attested wheel from the intended release when reproducing an audit.
