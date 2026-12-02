# ULTRON focused website and runtime security review

**Review date:** 2026-12-01  
**Scope:** Static GitHub Pages frontend, browser runtime/configuration contract, public Supabase status integration, deployed Edge Function metadata/source available through the connected Supabase project, repository CI workflows, direct dependency declarations, and current tracked frontend source.

This is a focused engineering review, not a penetration test, complete source-history secret scan, formal dependency-license inventory, or security certification.

## Executive findings

- The website requires no login or sign-up. No public account-specific training history, checkpoint actions, pairing UI, or training job mutation controls are present.
- The browser calls the same-origin servers.json manifest and the fixed Supabase training-control public_status action. It does not invoke an external AI API or dispatch a model-training job.
- The RAM control is a requested workload memory budget saved in this browser. It does not reserve or limit physical RAM, GPU VRAM, or a hosted runner.
- Generic status has fresh, stale, offline, and unavailable states, retains the last successful response with an age, times out, and refreshes periodically only while a status page is active.
- Provider manifest values are schema-validated before rendering. Links must be HTTPS and directory entries must keep execution disabled.
- External Google Fonts import was removed. The site now uses system fonts.
- A pinned TypeScript development dependency, npm lockfile, pinned Python test dependencies, automated npm/pip advisory checks, Dependabot updates, and a focused static browser-source scan have been added.
- Supabase still has owner-side configuration findings (below). No production Supabase settings, Edge Functions, tables, or policies were modified during this review.

## Browser network and execution boundary

| Browser surface | Current behavior | Security boundary |
|---|---|---|
| servers.json | Same-origin GET with cache: no-store | Parsed with strict schema-v1 provider-directory validation; unknown fields, invalid HTTPS URLs, duplicate IDs, and execution-enabled providers are rejected. |
| Supabase training-control | POST to one fixed endpoint with a publishable key and the public_status action | Generic service flags only. No Authorization bearer token, owner ID, checkpoint, job history, or provider credentials are sent. |
| Provider site hyperlinks | Open only after the user activates an official provider link | No automatic OAuth flow, notebook connection, data upload, runtime creation, or training dispatch. |
| Math and graph tools | Local deterministic browser code | No dynamic evaluation or external AI inference endpoint. Graph labels are XML-escaped before SVG insertion. |
| Memory Vault | Browser IndexedDB and bounded JSON import/export | No automatic Supabase upload or cross-device sync. Treat exported memory files as private user data. |

The browser status integration contains a publishable key (the browser-safe key type). It does not contain a Supabase service-role key, Supabase secret key, GitHub token, or owner ID. The GitHub integration token and owner identity are read by the Edge Function from server-side environment secrets; their values were not inspected or exposed by this review.

The public status function is deployed with verify_jwt=false, but its public public_status branch is intentionally generic and requires the publishable API key and an allowed Origin. Other deployed health, status, start, and stop actions manually verify a signed-in user and compare the user ID with a server-side owner ID before proceeding. The static website calls none of those actions and has no UI for them. CORS and a publishable API key are not authentication; the server-side owner check remains the actual owner-action boundary.

## Runtime status and resource contract

- A successful status response is displayed with its timestamp and age.
- A failed refresh preserves the last successful response but changes its state to stale; it is not relabelled as current.
- Offline devices display offline/stale status and send no status request until network availability returns.
- Status polling is bounded to a 60-second interval while the Training or Backend page is active, and stops when navigating away or when the document is hidden.
- Status requests still have a 10-second timeout in the Supabase client.
- The slider value is exported to the runtime configuration as a requested preference only. No runtime currently enforces it; no physical-memory guarantee is made.
- Provider directory entries are informational and always have execution_enabled=false.

## Input, rendering, file and serialization review

- The static math parser constrains expression length and token count and accepts only a documented grammar. It does not use eval or new Function.
- The graph parser restricts tokens/functions and escapes expression text before it is placed in SVG title/aria attributes.
- Dynamic text fields in status, provider directory and error messages use text nodes or the existing HTML-escape helper before templated rendering.
- Memory import is JSON-only, has an explicit byte/record bound, validates store names and record shapes, and writes through IndexedDB transactions. It is not a general-purpose object or executable-code deserializer.
- Backend status request bodies are bounded by the deployed Edge Function before JSON parsing. Error details returned to public clients are intentionally generic.
- Python checkpoint code uses checksum validation and torch.load with weights_only=true; this is outside the browser path but is part of the wider project serialization boundary.

## Secrets and repository permissions

- Added .gitignore entries for environment files, common private-key extensions, local secrets directories, generated model/checkpoint files, and local data artifacts. Ignore rules prevent accidental addition of untracked files; they do not remove already committed secrets or scan Git history.
- Added a focused static scan for common token/private-key patterns, unsafe dynamic-code primitives, known AI-provider API hosts, remote CSS imports, and unexpected browser fetch surfaces. This scan checks selected current frontend source files only. It is heuristic and is not a substitute for GitHub secret scanning, full Git-history scanning, or incident response.
- Current GitHub Actions workflows declare permissions: contents: read. The seed-data workflow is workflow_dispatch only, and its job requires both the explicit confirmation input and repository variable ULTRON_SEED_IMPORT_ENABLED == 'true'. It does not run on every push or pull request.
- The frontend Node dependency is pinned and locked. Python runtime constraints remain range-based because PyTorch wheel selection varies by CPU/CUDA environment; CI-only test packages are pinned separately. Weekly Dependabot checks are enabled for npm, pip, and GitHub Actions.
- GitHub Actions workflows currently use major-version tags such as actions/checkout@v7, actions/setup-python@v7, actions/setup-node@v7, and actions/upload-artifact@v7, not full commit-SHA pins. Dependabot is enabled, but an action immutability/SHA-pinning pass remains a separate hardening item.

## Dependency and license review boundary

| Group | Declared dependency treatment | Review status |
|---|---|---|
| Browser build | TypeScript 7.0.2, exact version in package.json and package-lock.json; npm audit workflow | Locked; TypeScript package metadata identifies Apache-2.0. |
| Python runtime | torch>=2.2,<3.0 in requirements-ai.txt and pyproject.toml | Range-based, not a full hash lock. Wheel selection depends on target runtime. Audited by pip-audit in CI. |
| Python tests | pytest==9.2.0, sympy==1.14.0 in requirements-test.txt | Exact CI pins; audited by pip-audit. |
| Optional seed tooling | datasets>=5.0.1,<6, fsspec>=2026.6.0,<2027, huggingface_hub>=0.27,<2 | Minimums include fixes for PYSEC-2026-3716 and PYSEC-2026-4217 found on the first audit run; re-audited by pip-audit. No seed data is downloaded by the security workflow. |

A top-level project LICENSE file was not found during this review. The transitive dependency license inventory is now generated at [docs/DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md) (regenerate with `python tools/dependency_licenses.py`); it has not yet received owner review. The project owner must choose the project’s distribution license and complete the license/SBOM review before making a release or distribution claim.

## Live Supabase findings — owner actions required

The connected project was inspected read-only on 2026-11-28:

1. Project ultron-memory was ACTIVE_HEALTHY in the ap-south-1 region. This is database availability status, not a statement that all security settings are clean.
2. The security advisor reports auth_leaked_password_protection disabled (WARN). The current Supabase password-security documentation says this breached-password check is available on Pro and above. The organization is currently on the Free plan. The owner must decide whether to upgrade to a supported plan and enable the setting, or explicitly accept this limitation. No plan change or Auth configuration change was made. See [Supabase password security](https://supabase.com/docs/guides/auth/password-security#password-strength-and-leaked-password-protection).
3. The security advisor reports three retired tables with RLS enabled but no policies: public.ultron_devices, public.ultron_pairing_challenges, and public.ultron_pairing_rate_limits (INFO). RLS without policies denies ordinary client-role access, but the owner should verify no trusted function or service-role workflow still depends on these tables, back up any needed data, and then decide whether to remove them or add explicit deny policies. This review did not alter the database.
4. Deployed device-control reports ACTIVE in Supabase metadata, but its deployed handler always returns HTTP 410 and rejects pairing/heartbeat work. Its CORS allow-origin still points to the retired shayaanfarsheed-cmd.github.io site rather than the current ultron1846-oss.github.io site. The handler is fail-closed; the owner should decide whether to decommission the function and its unused tables after dependency review.
5. Deployed training-control is version 8 with verify_jwt=false and manual user/owner validation for non-public actions. Its owner-only start action references .github/workflows/cpu-diagnostic.yml, which was not present in the current repository workflow directory at review time. The owner should decide whether to restore/replace that diagnostic workflow or retire those legacy actions. The public website does not call them.
6. Verify GitHub secret-scanning and push-protection settings in repository settings; their enablement could not be confirmed through the available repository interface.

## Owner acceptance still required

- Test the deployed site in actual iPad Safari in portrait and landscape, including mobile navigation, touch targets, status offline/reconnect behavior, and local export/import. Automated tests cannot substitute for real-device browser acceptance.
- Decide on Supabase Pro+ leaked-password protection or record acceptance of the Free-plan limitation.
- Review/retire the three RLS-protected pairing/device tables after checking dependencies and backups.
- Decommission or formally retain the HTTP-410 device-control function; reconcile its stale CORS origin if it remains deployed.
- Resolve the stale owner-only CPU diagnostic workflow reference.
- Choose a project license and complete transitive dependency license review.
- Review GitHub secret scanning/push protection and consider pinning GitHub Actions to full commit SHAs.

No training job, optimizer step, corpus generation, Supabase mutation, production deployment, or external AI API call was performed for this review.


## Phase 10 review addendum — 2026-12-01

The repository's current workflow files and package manifest were rechecked against this review. The earlier review's action-version and TypeScript-version statements were stale and have been corrected above. The workflows now use major-version v7 tags for checkout/setup-node/setup-python/upload-artifact, but tags are mutable references and are not equivalent to immutable commit-SHA pins.

The Phase 9 replacement PR adds an inference fixture benchmark and CI artifact. Its results are random-initialized CPU software-contract measurements only. The benchmark does not evaluate a trained checkpoint, model quality, hard physical-memory enforcement, or iPad performance.

Remaining owner acceptance is unchanged: actual iPad Safari testing, live Supabase configuration decisions, project license and owner review of the generated transitive license inventory ([docs/DEPENDENCY_LICENSES.md](DEPENDENCY_LICENSES.md)), secret-scanning/push-protection confirmation, and any runtime/provider acceptance must be recorded by the owner. Automated CI cannot complete these account/device actions.

No production settings, Supabase resources, training, optimizer step, or corpus generation were changed by this documentation review.

## Automated validation evidence — PR #206 (2026-11-28)

Exact tested branch head: `7a787e96c49e2a44bc30979779e449c823c219d2`.

- Node Tests run `46105870615`: passed, 127 tests, 0 failures.
- Python AI Core run `46105870624`: passed, 681 tests; CPU forward/backward smoke passed and explicitly performed no optimizer step or training run.
- Level 1 Math Tooling run `46105870635`: passed, 5/5 tests including 5,000 randomized cases.
- Security and dependency audit run `46105870639`: passed. npm install lock validation, npm audit, focused static frontend source scan, and pip-audit against `requirements-ai.txt`, `requirements-test.txt`, and `requirements-seed.txt` all passed. pip-audit reported no known vulnerabilities in those declared dependency sets after the seed dependency minimums were raised to address `PYSEC-2026-3716` (`datasets`) and `PYSEC-2026-4217` (`fsspec`).

These checks establish the software behavior and audited dependency versions on this commit. They do not establish the absence of unknown vulnerabilities, a reviewed transitive license inventory, protection against secrets in Git history, security certification, real-device iPad behavior, or owner-side Supabase hardening. PR #206 was closed unmerged on 2026-11-28 after being superseded by integrated PR #207 (merged as `85412fd`); its website runtime-status and browser-security content is present in `main` through #207. Independent review of the merged tree remains pending.

## Phase 12 live backend recheck — 2026-12-01

A read-only connected-project recheck was performed after the earlier 2026-11-28 inspection. The project is `ACTIVE_HEALTHY`. Current Supabase advisor checks completed for security, performance, and health.

- `auth_leaked_password_protection`: warning remains. The connected organization is on the Free plan; enabling this Supabase Auth feature may require a supported paid plan. This is an owner plan/security decision, not a repository code fix.
- `rls_enabled_no_policy`: informational finding remains on `public.ultron_devices`, `public.ultron_pairing_challenges`, and `public.ultron_pairing_rate_limits`. Current table listing showed zero rows for these tables. RLS with no policies denies ordinary client-role access; retain this fail-closed posture until dependencies are checked and owner decides to remove the retired schema.
- Performance advisor: 9 unindexed foreign-key constraints and 4 unused indexes were reported. These are advisory; do not drop or add indexes blindly. Validate query patterns and migration rollback before any owner-approved DDL.
- Edge Function inventory: `training-control` version 8 and `device-control` version 4 are both marked ACTIVE with `verify_jwt=false`. Their handler behavior was inspected directly.
- `device-control` always returns HTTP 410 and states device pairing is permanently retired. It does not issue pairing or heartbeat operations. Its CORS allow-origin still references the retired `shayaanfarsheed-cmd.github.io` site. Decommissioning is preferable to merely updating CORS if no supported client remains.
- `training-control` exposes a generic public status branch. Non-public actions manually validate a bearer session against Supabase Auth and compare its user ID to the server-side owner ID. The owner-only `start` action attempts to dispatch `.github/workflows/cpu-diagnostic.yml`, which is absent from the current repository workflow tree; the website does not invoke this action. Decide whether to retire these legacy controls or restore a safe diagnostic adapter in a separately reviewed change.

No function deployment, database migration, table/index change, secret read, Auth setting change, GitHub workflow dispatch, or Supabase mutation was performed.
