from __future__ import annotations

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = (ROOT / ".github/workflows/pipeline.yml").read_text(encoding="utf-8")
AUTO = (ROOT / ".github/workflows/auto-release.yml").read_text(encoding="utf-8")


def job_block(text: str, name: str) -> str:
    match = re.search(rf"(?m)^  {re.escape(name)}:\n", text)
    if not match:
        raise AssertionError(f"job {name} not found")
    next_job = re.search(r"(?m)^  [A-Za-z0-9_-]+:\n", text[match.end():])
    end = match.end() + next_job.start() if next_job else len(text)
    return text[match.start():end]


class ReleaseWorkflowControlTest(unittest.TestCase):
    def test_prepare_and_publish_are_separate_environments(self) -> None:
        prepare = job_block(PIPELINE, "prepare-assets")
        verify = job_block(PIPELINE, "verify-prepared")
        publish = job_block(PIPELINE, "publish-approved")
        self.assertIn("environment: rillml-release-prepare", prepare)
        self.assertIn("environment: rillml-release-publish", publish)
        self.assertNotIn("environment:", verify)
        self.assertIn("needs: [release-admission, verify-prepared]", publish)
        self.assertIn("needs: release-admission", verify)

    def test_prepare_has_no_public_upload_or_registry_publish(self) -> None:
        prepare = job_block(PIPELINE, "prepare-assets")
        self.assertNotIn("cargo publish", prepare)
        self.assertNotIn("gh release create", prepare)
        self.assertNotIn("gh release upload", prepare)
        self.assertNotIn("git tag -a", prepare)
        self.assertIn("Upload controlled PREPARE artifact", prepare)
        self.assertIn("release_prepared_assets.py", prepare)

    def test_tag_and_public_upload_only_in_approved_publish(self) -> None:
        publish = job_block(PIPELINE, "publish-approved")
        self.assertIn("Create or verify the immutable tag only after PUBLISH approval", publish)
        self.assertIn("cargo publish", publish)
        self.assertIn("gh release create", publish)
        self.assertIn("Reverify bytes and approved manifest digest", publish)

    def test_auto_release_never_creates_a_tag(self) -> None:
        self.assertNotIn("git tag -a", AUTO)
        self.assertNotIn("git push", AUTO)
        self.assertIn("release_phase=prepare", AUTO)
        self.assertIn("source_sha=", AUTO)
        self.assertIn("scope_sha256=", AUTO)
        self.assertIn("test -f release-scope.json", AUTO)

    def test_post_release_jobs_use_approved_publish(self) -> None:
        self.assertNotIn("needs: publish\n", PIPELINE)
        self.assertNotIn("needs.publish.outputs", PIPELINE)
        self.assertIn("needs: publish-approved", PIPELINE)
        self.assertIn("needs.publish-approved.outputs", PIPELINE)

    def test_release_inputs_require_prepare_identity(self) -> None:
        self.assertIn("release_phase:", PIPELINE)
        self.assertIn("source_sha:", PIPELINE)
        self.assertIn("prepare_run_id:", PIPELINE)
        self.assertIn("scope_sha256:", PIPELINE)
        self.assertIn("prepared_sha256:", PIPELINE)

    def test_publish_requires_the_exact_approved_manifest_digest(self) -> None:
        admission = job_block(PIPELINE, "release-admission")
        verify = job_block(PIPELINE, "verify-prepared")
        publish = job_block(PIPELINE, "publish-approved")
        self.assertIn('[[ "$PREPARED_SHA256" =~ ^[0-9a-f]{64}$ ]]', admission)
        self.assertIn('test "$actual" = "$EXPECTED_PREPARED_SHA256"', verify)
        self.assertIn('EXPECTED_PREPARED_SHA256: ${{ inputs.prepared_sha256 }}', verify)
        self.assertIn('test "$actual" = "$EXPECTED_PREPARED_SHA256"', publish)
        self.assertIn(
            "EXPECTED_PREPARED_SHA256: ${{ needs.verify-prepared.outputs.prepared_sha256 }}",
            publish,
        )

    def test_crate_rebuild_precedes_tag_and_registry_upload(self) -> None:
        publish = job_block(PIPELINE, "publish-approved")
        rebuild = publish.index("Rebuild and compare every crate before any public side effect")
        tag = publish.index("Create or verify the immutable tag only after PUBLISH approval")
        upload = publish.index("Publish prepared crates in dependency order")
        self.assertLess(rebuild, tag)
        self.assertLess(tag, upload)
        rebuild_block = publish[rebuild:tag]
        self.assertIn('cmp "$archive" "$rebuilt"', rebuild_block)
        self.assertNotIn("CARGO_REGISTRY_TOKEN", rebuild_block)
        self.assertIn("https://static.crates.io/crates/", rebuild_block)

    def test_signing_secret_is_only_in_protected_prepare(self) -> None:
        prepare = job_block(PIPELINE, "prepare-assets")
        publish = job_block(PIPELINE, "publish-approved")
        self.assertIn("secrets.RILL_SIGNING_KEY_HEX", prepare)
        self.assertNotIn("secrets.RILL_SIGNING_KEY_HEX", publish)

    def test_prepare_builds_from_exact_source_not_dispatch_head(self) -> None:
        prepare = job_block(PIPELINE, "prepare-assets")
        publish = job_block(PIPELINE, "publish-approved")
        # PREPARE must never silently rebuild from the dispatch head, and the
        # checked-out source is always the frozen release source. PUBLISH must
        # check out that same source: cargo embeds the commit in
        # .cargo_vcs_info.json, so its crate bytes are only reproducible there.
        self.assertNotIn("ref: ${{ inputs.source_sha }}", prepare)
        self.assertNotIn("ref: ${{ github.sha }}", prepare)
        self.assertIn("ref: ${{ inputs.source_sha }}", publish)
        self.assertIn("RILL_PACK_EXPECTED_SHA: ${{ inputs.source_sha }}", prepare)
        self.assertIn('RILL_PACK_ZIG_ACCEPTED_SHA" != "$SOURCE_SHA"', prepare)
        self.assertIn('test "$main_sha" = "$GITHUB_SHA"', job_block(PIPELINE, "release-admission"))

    def test_both_phases_bind_the_same_preflight_snapshot(self) -> None:
        admission = job_block(PIPELINE, "release-admission")
        prepare = job_block(PIPELINE, "prepare-assets")
        verify = job_block(PIPELINE, "verify-prepared")
        publish = job_block(PIPELINE, "publish-approved")
        self.assertIn("scope_sha256:", PIPELINE)
        self.assertIn("workflow_scope_sha256:", PIPELINE)
        self.assertIn("preflight_sha256:", PIPELINE)
        self.assertIn('[[ "$WORKFLOW_SCOPE_SHA256" =~ ^[0-9a-f]{64}$ ]]', admission)
        self.assertIn('[[ "$PREFLIGHT_SHA256" =~ ^[0-9a-f]{64}$ ]]', admission)
        for block in (prepare, verify, publish):
            self.assertIn("--preflight-sha256", block)
            self.assertIn("PREFLIGHT_SHA256", block)
        self.assertIn("vars.RILLML_PREFLIGHT_SHA256", AUTO)
        self.assertIn("vars.RILLML_FINAL_SCOPE_SHA256", AUTO)
        self.assertIn("-f preflight_sha256=", AUTO)
        self.assertIn("-f scope_sha256=", AUTO)
        self.assertIn("-f workflow_scope_sha256=", AUTO)

    def test_release_runtime_macos_runner_is_supported(self) -> None:
        build = job_block(PIPELINE, "build-runtime")
        self.assertIn("runner: macos-15", build)
        self.assertNotIn("macos-14", PIPELINE)

    def test_publish_same_run_rerun_is_fail_closed(self) -> None:
        admission = job_block(PIPELINE, "release-admission")
        self.assertIn('"${GITHUB_RUN_ATTEMPT:-1}" != "1"', admission)
        self.assertIn("PUBLISH cannot be rerun inside the same workflow run", admission)
        self.assertIn("retry_reason:", PIPELINE)

    def test_frozen_file_scope_is_verified_and_used_for_upload(self) -> None:
        prepare = job_block(PIPELINE, "prepare-assets")
        verify = job_block(PIPELINE, "verify-prepared")
        publish = job_block(PIPELINE, "publish-approved")
        for block in (prepare, verify, publish):
            self.assertIn("--verify-prepared", block)
        self.assertIn("--prepared-manifest prepared/dist/PREPARED_ASSETS.json", verify)
        self.assertIn("--github-upload-list", publish)
        self.assertNotIn('gh release upload "$RELEASE_TAG" "${assets[@]}" --clobber', publish)
        self.assertIn("test -n \"$RETRY_REASON\"", publish)

    def test_feed_waits_for_pointer_and_all_public_verification(self) -> None:
        feed = job_block(PIPELINE, "notify-feed")
        self.assertIn("needs: [publish-approved, move-index-pointer]", feed)
        self.assertIn("needs.move-index-pointer.result == 'success'", feed)

    def test_unprotected_runtime_build_never_reads_apple_secrets(self) -> None:
        build = job_block(PIPELINE, "build-runtime")
        self.assertNotIn("APPLE_CERTIFICATE", build)
        self.assertNotIn("APPLE_SIGNING_IDENTITY", build)
        self.assertIn("unsigned/notarized=false", build)

    def test_main_and_workflow_sha_are_stationary_through_publish(self) -> None:
        admission = job_block(PIPELINE, "release-admission")
        publish = job_block(PIPELINE, "publish-approved")
        # Release tooling always executes from the current main tip.
        self.assertIn('test "$main_sha" = "$GITHUB_SHA"', admission)
        tag_step = publish[publish.index("Create or verify the immutable tag"):]
        self.assertIn('test "$main_sha" = "$GITHUB_SHA"', tag_step)
        # It may be newer than the frozen release source ONLY for a recorded
        # same-tag retry: explicit retry_reason, provable descent from the
        # release source SHA, and an already existing immutable tag/Release.
        # No release byte is ever taken from the newer revision.
        for block in (admission, tag_step):
            self.assertIn('if [[ "$GITHUB_SHA" != "$SOURCE_SHA" ]]', block)
            self.assertIn('test -n "$RETRY_REASON"', block)
            self.assertIn("compare/${SOURCE_SHA}...${GITHUB_SHA}", block)
            self.assertIn('!= "ahead"', block)
        self.assertIn('"$tooling_ahead" == true && "$tag_exists" != true', admission)
        self.assertIn('gh api "repos/${GITHUB_REPOSITORY}/git/ref/tags/$RELEASE_TAG" >/dev/null 2>&1', tag_step)
        self.assertIn('gh release view "$RELEASE_TAG" >/dev/null 2>&1', tag_step)
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("/prepared/", gitignore)


if __name__ == "__main__":
    unittest.main()
