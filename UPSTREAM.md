# Tracking Hindsight's Hermes plugin

`upstream` is our release-only branch, starting at the original `8c42cbb` import.
Each subsequent commit is one snapshot of `hindsight-integrations/hermes` plus
Hindsight's root `LICENSE`. This preserves our common ancestor without importing
server history. Keep custom code and this helper off `upstream`.

Track **stable `integrations/hermes/vX.Y.Z` tags** in
[hindsightai/hindsight](https://github.com/hindsightai/hindsight), not server tags
or `main`. A plugin release may precede a Hermes catalog update. Check the target
Hermes catalog pin separately before adopting a release.

## Check (Git and Python 3.11+)

Run from a checkout containing the helper. Refresh the remote-tracking ref first,
including in a single-branch clone:

```sh
git fetch origin refs/heads/upstream:refs/remotes/origin/upstream
python3 scripts/upstream.py
```

The helper checks the recorded source commit against the official tag and reports
the latest stable plugin version. No scheduled job, automatic merge or deployment.
To compare the entire current snapshot with the official source, pass the current
version, for example `python3 scripts/upstream.py --prepare v2.0.0`.

## Prepare and publish a later release

1. Check your Git author and committer identity. Run `python3 scripts/upstream.py --prepare vX.Y.Z`
   with the selected newer version. This creates **only a local** `import/hermes-vX.Y.Z`
   branch based on `origin/upstream`. It does not switch branches, stage files or push.
2. Inspect `git diff refs/remotes/origin/upstream refs/heads/import/hermes-vX.Y.Z`. Review the license,
   dependencies, provider hooks and release notes. Run tests in a separate checkout.
3. After approval, fast-forward the shared snapshot branch with
   `git push origin refs/heads/import/hermes-vX.Y.Z:refs/heads/upstream`. Never force-push.
   Refresh `origin/upstream` and confirm its tip matches the reviewed commit.
4. Merge `origin/upstream` into a separate integration branch based on the target
   branch. Resolve conflicts, test and review before merging. Preserve the merge
   ancestry so the next comparison starts at this release.

For offline helper tests run `python3 scripts/test_upstream.py`.
