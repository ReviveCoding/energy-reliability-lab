# Windows and WSL workspace layout

Use a separate checkout for the published research distribution. The Windows checkout is `E:\Project11\energy-reliability-lab`; the original versioned research workspace remains separate. WSL can use `/mnt/e/Project11/energy-reliability-lab` or a clone on its own ext4 filesystem.

Create a Python 3.12 environment for each operating system. A Windows virtual environment cannot be used as a Linux environment. Install the pinned packages in `requirements.txt` and follow [reproducibility](REPRODUCIBILITY.md).

From the repository root, verify the publication inventory and run bounded checks:

```bash
python -B scripts/verify_release.py
python -B scripts/ci.py --output ../energy-ci-results
```

Choose a new output directory outside the checkout. Scientific source and saved experimental evidence remain read-only during these checks. The repository's byte-preserving Git attributes keep recorded hashes consistent on Windows and Linux.

Full historical evidence auditing requires the original raw archives in addition to the publication checkout. Keep those archives separate and verify their recorded checksums before reconstructing an archival experiment tree. The [reproduction guide](REPRODUCIBILITY.md) distinguishes this operation from source verification and contract CI.
