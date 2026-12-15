# Transfer notes

This revision keeps the existing DP800 experiment design and adds a workstation-to-HPC workflow. Start from a fresh run directory. Earlier ledger files and scaled-mask scores are incompatible with this protocol.

- The matched comparison adds an explicit U-Net++ trial and an Attention U-Net with trainable gates on four ResNet-34 skip paths. Both are also available to the agent.
- All trials score the same native-resolution masks. Split validation checks counts, IDs, optional field groups, dimensions and label values. The prepared subset is supplied separately.
- A shared acceptance rule and model selector keep the reported validation score paired with the tested checkpoint. Every seed saves its weights. Final assessment uses those files directly.
- B2 and B2-noLit both diagnose errors. B2 and B3 require verified references from successful Valency responses. The comparison logs cited papers, attempted changes, cost and outcomes.
- The default configuration uses no downloaded weights and three pilot iterations per agent arm. Slurm templates and a scheduler-independent file handoff are included. Cluster account and environment details remain site-specific.
- The report includes all architecture candidates, validation panels, per-phase metrics, phase-fraction errors and research costs. The optional validation panels are produced separately using the command in the README.

The archive contains source, configuration, scripts, documentation and tests. It excludes data, credentials, weights, environment packages, caches, logs and benchmark results. No result here establishes that a particular architecture performs best on DP800.
