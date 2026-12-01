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

## Move the project to another computer

Keep the publication checkout and the original research delivery separate. A copy of the publication checkout supports the bounded release checks above. Continuing or auditing an archived experiment also requires its original source package, all raw-result archive parts, external input data, and checksum manifests.

Preserve the original archive files before extracting a working copy. Verify the recorded archive hashes and restore all parts into the documented common parent directory. Recreate a fresh Python environment on the destination computer; Windows and WSL virtual environments contain machine-specific paths and are not portable research inputs.

The original `energy-v15` directory may be a Git worktree whose `.git` file points into `energy-v14/.git/worktrees/`. Copying that worktree alone does not preserve its history. Preserve the owning repository and its refs in a verified Git bundle, then clone the bundle and recreate worktrees at the destination. Keep the original source and result snapshots intact while creating the new working checkout. Git history and source archives complement the raw archives; neither substitutes for the other.

After reconstruction, confirm the intended branch and commit, run the appropriate file-integrity checks, and follow the archived stage and lock requirements in [reproducibility](REPRODUCIBILITY.md). Copying an old environment or passing contract CI does not establish that the original scientific runtime and full evidence have been restored.

## Historical v14 worktree helpers

`scripts/create_worktrees.ps1` and `scripts/create_worktrees.sh` create new v14 branches and sibling worktrees. They require an explicit reviewed base ref from the checkout being used. They do not restore existing research branches or select a historical baseline automatically.

Run the helper in a separate working copy that contains the intended base commit:

```powershell
powershell -NoProfile -File scripts/create_worktrees.ps1 -BaseBranch YOUR_REVIEWED_REF
```

```bash
BASE_BRANCH=YOUR_REVIEWED_REF bash scripts/create_worktrees.sh
```

Replace `YOUR_REVIEWED_REF` with the verified local ref or commit. Each helper finds its own repository from its script location and creates `energy-v14-worktrees/<project>` next to that repository. It checks all five branch names and destination paths before creating any worktree, and stops if one already exists. Use the original research backup and recovery procedure when branches already contain completed experiments.
