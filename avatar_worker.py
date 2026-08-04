from __future__ import annotations

import asyncio
import os

from temporalio.client import Client
from temporalio.worker import Worker

from avatar_activities import generate_avatar_video
from avatar_workflows import AvatarVideoWorkflow


async def main():
    address = os.environ.get("TEMPORAL_ADDRESS")
    if not address:
        raise SystemExit("TEMPORAL_ADDRESS is not set")
    namespace = os.environ.get("TEMPORAL_NAMESPACE", "default")
    task_queue = os.environ.get("TEMPORAL_TASK_QUEUE", "avatar-jobs")

    client = await Client.connect(address, namespace=namespace)
    worker = Worker(
        client,
        task_queue=task_queue,
        workflows=[AvatarVideoWorkflow],
        activities=[generate_avatar_video],
    )
    print(
        f"Avatar Temporal worker listening on task queue {task_queue!r} "
        f"(address={address}, namespace={namespace})"
    )
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
