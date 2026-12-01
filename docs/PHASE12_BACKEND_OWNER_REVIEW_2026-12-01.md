# Phase 12 — backend and owner acceptance review

**Review date:** 2026-12-01  
**Scope:** Read-only repository, connected Supabase project, current advisor results, deployed Edge Function source, table metadata, and public frontend integration.  
**Decision:** The read-only audit is complete for this pass. **Phase 12 remains open** because several cleanup and acceptance decisions require the project owner.

## 1. Project status

The connected project `ultron-memory` (`euhmejpaswmdpsutbtse`) is `ACTIVE_HEALTHY` in `ap-south-1`. Supabase security, performance, and health advisor checks reported as complete. This is an availability and lint result, not a security certification.

The current public website is still an account-free static site. Its Supabase integration calls only the fixed `public_status` action using a publishable key; it does not send a bearer token, owner ID, checkpoint, job history, or provider credentials. The website does not expose signup, device pairing, or training-job mutation controls.

## 2. Live advisor findings

| Finding | Current result | Assessment |
|---|---|---|
| Leaked-password protection | Warning: disabled | Owner plan/configuration decision. The organization is on Free; confirm whether a plan change is acceptable or document acceptance of this limitation. |
| RLS enabled, no policy | 3 tables: `ultron_devices`, `ultron_pairing_challenges`, `ultron_pairing_rate_limits` | Informational and fail-closed for ordinary client roles. These tables belong to retired pairing/device functionality. Live table metadata showed zero rows in each. |
| Unindexed foreign keys | 9 | Performance advisory; verify access patterns before adding indexes. |
| Unused indexes | 4 | Candidate cleanup only; usage stats may be reset or workload-dependent. Do not drop without checking query paths and rollback. |

The three retired tables have no RLS policies. This does not by itself expose rows to ordinary client roles, but privileged functions/service-role paths must be reviewed before removing the schema.

## 3. Deployed Edge Functions

### `device-control` — version 4

- Supabase metadata: ACTIVE; `verify_jwt=false`.
- Current source always responds with HTTP 410 and a message that device pairing is permanently retired.
- It does not create device credentials or process heartbeats.
- CORS still names the old `shayaanfarsheed-cmd.github.io` origin.
- **Disposition:** retired and fail-closed, but not decommissioned. Owner should confirm no external consumer, review backups/dependencies, then disable/delete the function and retired tables through a separately approved change. No deployment or deletion was performed.

### `training-control` — version 8

- Supabase metadata: ACTIVE; `verify_jwt=false`.
- The public `public_status` action is generic and read-only.
- Non-public actions manually validate the bearer token through Supabase Auth and compare the returned user ID with the server-side owner ID.
- The owner-only `start` action dispatches `.github/workflows/cpu-diagnostic.yml`. That workflow path is absent from the current repository's `.github/workflows/` directory.
- The static website does not call owner-only health/status/start/stop actions.

**Disposition:** decide whether these legacy owner controls are still needed. If retained, restore/replace the diagnostic workflow in a code-reviewed PR and revalidate token permissions. If not needed, remove the owner actions/function in a planned decommission, keeping the website's read-only status behavior only if still required.

## 4. Repository and security follow-up

Already documented in `docs/SECURITY.md`:
- Project-level license has not been selected.
- A complete transitive dependency license inventory/SBOM is outstanding.
- GitHub secret-scanning and push-protection settings require owner confirmation.
- GitHub Actions are pinned to major-version tags, not immutable full commit SHAs.
- Actual iPad Safari portrait/landscape and interaction acceptance remains owner testing.

## 5. Owner action register

1. Decide whether to upgrade to a supported Supabase plan and enable leaked-password protection, or explicitly accept the current Free-plan limitation.
2. Confirm retired device/pairing functionality has no external consumers; review backups and privileged-function dependencies before decommissioning the active 410 function and three tables.
3. Decide whether to retain or retire `training-control` owner actions. Its CPU diagnostic workflow target is currently missing.
4. Complete actual iPad Safari acceptance later (Phase 17, deferred by owner).
5. Choose a project license; review dependency licenses and generate/review the SBOM before release.
6. Confirm GitHub secret scanning and push protection; consider SHA-pinning Actions.

## 6. Safety and evidence boundary

This review was read-only. No Supabase settings, Auth configuration, secrets, Edge Functions, tables, indexes, migrations, GitHub workflow dispatches, production datasets, model weights, or training state were changed. No training, optimizer step, production corpus generation/download, remote training, or external AI API call occurred.

Phase 12 can only be closed after the owner-only decisions are resolved and the selected cleanup is independently checked. Phase 17 acceptance testing remains deferred.
