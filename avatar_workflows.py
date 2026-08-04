from __future__ import annotations

from datetime import timedelta

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    from avatar_activities import generate_avatar_video
    from avatar_common import AvatarJob, AvatarJobResult


@workflow.defn(name="AvatarVideoWorkflow")
class AvatarVideoWorkflow:
    """Generates an avatar video from catalog assets (audio clip and avatar image)."""

    @workflow.run
    async def run(self, job: AvatarJob) -> AvatarJobResult:
        return await workflow.execute_activity(
            generate_avatar_video,
            job,
            start_to_close_timeout=timedelta(hours=2),
            retry_policy=workflow.RetryPolicy(maximum_attempts=3),
        )
