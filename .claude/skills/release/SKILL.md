---
name: release
description: Release react-native-learnkit and learnkit-export (npm and PyPI) - version bump in all four places, changelog, release PR, tag, npm stage approval, install check, compatibility files, plan doc. Use this whenever the user asks to release, publish, ship, cut, tag or bump a version (e.g. "release 0.3.0", "let's ship a patch", "publish to npm"), or when a milestone's work is merged and the next step is a release, even if they don't say the word "release".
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

First check that the previous version's compatibility files are on main
(`ls test/compat`): if its compat PR hasn't merged, say so and wait. The
Python tests want a folder for every released version, so tagging without
it fails the release workflow.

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
  - Unchanged: "files written for 0.x load in 0.y".
  - Changed for every file: say which files need re-exporting.
  - Changed only for some files (the usual case: the exporter writes the
    new `schema_version` only when a file uses the new field, as with
    multi-output classes in 0.15 and `transformer_weights` in 0.16): name
    those files, say they need the new runtime and that an older one
    refuses them with a message to upgrade, and that every other file is
    written as before and still loads.
- Files that use a step new in this release need the new runtime too:
  older runtimes refuse them by the step's name, with no format change.
  Say so in one line.
- Did the exporter change? `git diff v<previous> --stat -- python/learnkit_export`.
  If only the version moved, say "learnkit-export <version> has no changes
  of its own: the two packages share a version".

Run `npm run test:cpp`, the Python tests (`cd python && ../.venv/bin/python -m pytest -q`)
and `npm run typecheck`, then commit ("Release <version>", with the
session's attribution lines) and open the PR. Its body lists the four
places, the changelog summary with PR numbers, and the flow after merge.

## 3. After the user merges: check main

Merging is the user's step. Then:

```sh
git checkout main && git pull
gh run list --branch main --workflow CI --limit 2 --json databaseId,headSha,status,conclusion
```

The user has said not to wait for CI on main before tagging: GitHub's
runners are sometimes unavailable for a long time, and the release
workflow's first job runs the versions check and the tests itself, before
anything is published. So tag once main has the release commit. If main's
run for the release PR's base (the feature PR merged before it) has
already *failed*, stop and fix that first. If the release workflow's test
job fails, nothing was published: fix on a branch, delete the tag
(`git push origin :v<version>; git tag -d v<version>`) and start again with
the same version.

## 4. Tag

The user's "release X" or "merged" (for the release PR) is the go-ahead.

```sh
git tag v<version> && git push origin v<version>
gh run list --workflow Release --limit 1
gh run watch <run-id>
```

Wait for the "Stage on npm" job (`gh run view <run-id> --json jobs`), then
tell the user it's ready for them to approve, with the commands. Approval
needs their 2FA, and this machine's npm login can't list stages (E401), so
the user runs both; the `stage` command needs npm 12:

```sh
npx npm@12 stage list react-native-learnkit
npx npm@12 stage approve <stage-id>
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
git checkout main && git pull && git checkout -b compat-<version>
uv cache clean learnkit-export   # else uv may reuse an index lookup from before the publish
.venv/bin/python scripts/generate_compat_files.py <version>
npm run test:cpp
```

For a minor release, add (before generating) a few small models that use its new steps
or format fields to `models()` in `scripts/generate_compat_files.py`, under
a `# From <version>.` comment (older exporters skip them; older folders
are never regenerated), so the files apps will ship with it are pinned too.

Commit the folder and open a small PR ("Compatibility files for
<version>"). It must merge before the next release is tagged (step 2
checks).

## 6. Plan doc

The plan doc is the Claude Doc linked in the project memory (the "MVP plan
doc"). Record the release: the roadmap row and the milestone section say it
shipped, with the date. Read the section first; state facts plainly and
change only those lines.

## Report

Tell the user, briefly: the version, what it contains (two or three
lines), where it's published, and anything that didn't go to plan.
