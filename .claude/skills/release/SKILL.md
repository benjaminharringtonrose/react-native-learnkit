---
name: release
description: Release react-native-learnkit and learnkit-export (npm and PyPI) - version bump in all four places, changelog, release PR, tag after CI on main, npm stage approval, install check, plan doc. Use this whenever the user asks to release, publish, ship, cut, tag or bump a version (e.g. "release 0.3.0", "let's ship a patch", "publish to npm"), or when a milestone's work is merged and the next step is a release, even if they don't say the word "release".
---

# Releasing react-native-learnkit

A release publishes two packages from one tag: **react-native-learnkit** on npm
and **learnkit-export** on PyPI. They always share a version. The tag starts
`.github/workflows/release.yml`, which checks the versions, runs the tests,
stages the npm package (a maintainer approves it with 2FA), publishes to PyPI
by trusted publishing, and creates the GitHub release.

A tag and a publish can't be taken back (npm and PyPI never reuse a version),
so the order below is the point of this skill: everything that can fail
fails before the tag.

## 1. Decide the version

- Patch (`0.2.1`): fixes and docs, no new API.
- Minor (`0.3.0`): a roadmap milestone, new API, new steps. While the major
  is 0, a breaking change is also a minor, and the changelog says so first.
- A pre-release (`0.3.0-rc.1`) is staged on npm under the `next` dist-tag.
- If the user named the version, use it. Otherwise propose one with a
  one-line reason and go on.

## 2. Release PR

Branch from an up-to-date `main` (`git checkout main && git pull`), named
`release-<version>`.

**The version lives in four places** (the release workflow refuses a tag
that disagrees with any of them, and a Python test checks package.json
against the exporter):

| File | What |
|---|---|
| `package.json` | `"version"` |
| `package-lock.json` | the two root entries only: top-level `"version"` and `packages[""].version` (a dependency can have the same version string; don't touch those) |
| `cpp/LearnkitJsi.cpp` | `kVersion` |
| `python/learnkit_export/__init__.py` | `__version__` |
| `python/pyproject.toml` | `version` |

Check with `grep -rn '<old version>' package.json cpp/LearnkitJsi.cpp python/learnkit_export/__init__.py python/pyproject.toml`
that nothing is left.

**CHANGELOG.md:** turn `## Unreleased` into `## <version>`. For a minor,
open with one sentence on the theme (the milestone's name from the plan
doc), then the entries with the new API first, then safety and fixes, then
performance and tooling. Then say two things a user upgrading needs:

- Is the file format unchanged? Compare `kSchemaVersion` in `cpp/Model.h`
  with the previous tag (`git diff v<previous> -- cpp/Model.h python/learnkit_export/_format.py`).
  Unchanged: "files written for 0.x load in 0.y". Changed: say which files
  need re-exporting.
- Did the exporter change? `git diff v<previous> --stat -- python/learnkit_export`.
  If only the version moved, say "learnkit-export <version> has no changes
  of its own: the two packages share a version".

Run `npm run test:cpp`, the Python tests (`cd python && ../.venv/bin/python -m pytest -q`)
and `npm run typecheck`, then commit ("Release <version>", with the
session's attribution lines) and open the PR. Its body lists the four
places, the changelog summary with PR numbers, and the flow after merge.

## 3. After the user merges: wait for CI on main

Merging is the user's step. Then:

```sh
git checkout main && git pull
gh run list --branch main --workflow CI --limit 1   # the run for the merge commit
gh run watch <run-id> --exit-status
```

Make sure the run's head SHA is `git rev-parse HEAD`. A PR's own checks
can show "failed" when a job was cancelled by the merge; main's run is the
one that counts. Don't tag until it passes. If it fails, fix on a branch and
start again; the version can stay as it is because nothing was published.

## 4. Tag

The user's "release X" or "merged" (for the release PR) is the go-ahead.

```sh
git tag v<version> && git push origin v<version>
gh run list --workflow Release --limit 1
gh run watch <run-id>
```

The `npm` job stages the package and stops: tell the user it's ready for
them to approve, with the commands, because approval needs their 2FA:

```sh
npm stage list react-native-learnkit
npm stage approve <stage-id>
```

The PyPI and GitHub release jobs finish on their own.

## 5. Check it installed

After the user says they approved:

```sh
npm view react-native-learnkit version          # the new version
npm view react-native-learnkit dist-tags        # latest (or next for a pre-release)
curl -s -o /dev/null -w '%{http_code}\n' https://pypi.org/pypi/learnkit-export/<version>/json   # 200
gh release view v<version>
```

PyPI's project page and `/pypi/learnkit-export/json` can show the previous
version for a while after publishing (a cache); the per-version URL above is
the reliable check. For a stronger check, install both into a scratch
directory (`npm pack react-native-learnkit@<version>`, and
`pip download learnkit-export==<version> --no-deps`).

### The new version's compatibility files

Once learnkit-export is on PyPI, export files with it into
`test/compat/<version>/`, so the runtime's tests keep loading what this
exporter writes (a Python test fails until the folder is there):

```sh
.venv/bin/python scripts/generate_compat_files.py <version>
npm run test:cpp
```

Commit the folder on a branch and open a small PR ("Compatibility files for
<version>").

## 6. Plan doc

The plan doc is the Claude Doc linked in the project memory (the "MVP plan
doc"). Record the release: the roadmap row and the milestone section say it
shipped, with the date. Read the section first; state facts plainly and
change only those lines.

## Report

Tell the user, briefly: the version, what it contains (two or three
lines), where it's published, and anything that didn't go to plan.
