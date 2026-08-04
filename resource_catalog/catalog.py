from __future__ import annotations

import hashlib
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import boto3

CATALOG_PREFIX = "resource_catalog"

# MinIO connection info comes exclusively from environment variables.
ENV_ENDPOINT = "MINIO_ENDPOINT"
ENV_ACCESS_KEY = "MINIO_ACCESS_KEY"
ENV_SECRET_KEY = "MINIO_SECRET_KEY"
ENV_BUCKET = "MINIO_BUCKET"

# MinIO is S3-compatible; region is irrelevant but boto3 requires one.
REGION = "us-east-1"

_ENV_NAMES = (ENV_ENDPOINT, ENV_ACCESS_KEY, ENV_SECRET_KEY, ENV_BUCKET)


@dataclass
class CatalogConfig:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str


@dataclass
class Resource:
    """Metadata about a single catalogued asset."""

    key: str
    digest: str
    size: int
    mime_type: Optional[str] = None
    original_name: Optional[str] = None


def parse_config(environ: Mapping[str, str] = os.environ) -> CatalogConfig:
    """Build a catalog config from MINIO_* environment variables.

    Raises ``ValueError`` if any required variable is missing or empty.
    """
    missing = [name for name in _ENV_NAMES if not environ.get(name)]
    if missing:
        raise ValueError(f"Missing required env var(s): {', '.join(missing)}")
    return CatalogConfig(
        endpoint=environ[ENV_ENDPOINT].rstrip("/"),
        access_key=environ[ENV_ACCESS_KEY],
        secret_key=environ[ENV_SECRET_KEY],
        bucket=environ[ENV_BUCKET],
    )


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_of_file(path: Path) -> str:
    """Streaming SHA-256 digest suitable for large files."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_key(digest: str) -> str:
    """Sharded content-addressed key: resource_catalog/<ab>/<sha256>."""
    return f"{CATALOG_PREFIX}/{digest[:2]}/{digest}"


def digest_from_key(key: str) -> str:
    """Extract the SHA-256 digest from a catalog object key."""
    return key.rsplit("/", 1)[-1]


class Catalog:
    """Content-addressed asset store backed by MinIO.

    Assets are stored under keys derived from their SHA-256 hash, so identical
    content is uploaded once and shared across jobs. Generated outputs that
    should keep a readable key use ``put_file``/``put_bytes`` directly.
    """

    def __init__(self, config: CatalogConfig, client=None):
        self._config = config
        self._client = client or self._make_client(config)

    @staticmethod
    def _make_client(config: CatalogConfig):
        return boto3.client(
            "s3",
            endpoint_url=config.endpoint,
            aws_access_key_id=config.access_key,
            aws_secret_access_key=config.secret_key,
            region_name=REGION,
        )

    @property
    def config(self) -> CatalogConfig:
        return self._config

    @property
    def endpoint(self) -> str:
        return self._config.endpoint

    @property
    def bucket(self) -> str:
        return self._config.bucket

    def url(self, key: str) -> str:
        return f"{self.endpoint}/{self.bucket}/{key}"

    def exists(self, key: str) -> bool:
        try:
            self._client.head_object(Bucket=self.bucket, Key=key)
            return True
        except self._client.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] == "404":
                return False
            raise

    def store_bytes(
        self,
        data: bytes,
        *,
        mime_type: Optional[str] = None,
        original_name: Optional[str] = None,
    ) -> str:
        """Store bytes under a hash-derived key; returns the object key.

        Skips the upload if the content is already catalogued.
        """
        digest = sha256_of(data)
        key = object_key(digest)
        if self.exists(key):
            return key
        kwargs = {}
        if mime_type:
            kwargs["ContentType"] = mime_type
        if original_name:
            kwargs["Metadata"] = {"original_name": original_name}
        self._client.put_object(Bucket=self.bucket, Key=key, Body=data, **kwargs)
        return key

    def store_file(
        self,
        path: Path,
        *,
        mime_type: Optional[str] = None,
        original_name: Optional[str] = None,
    ) -> str:
        """Store a file under a hash-derived key; returns the object key."""
        digest = sha256_of_file(path)
        key = object_key(digest)
        if self.exists(key):
            return key
        if not mime_type:
            mime_type = mimetypes.guess_type(str(path))[0]
        extra_args = {}
        if mime_type:
            extra_args["ContentType"] = mime_type
        extra_args["Metadata"] = {"original_name": original_name or path.name}
        with open(path, "rb") as f:
            self._client.upload_fileobj(f, self.bucket, key, ExtraArgs=extra_args)
        return key

    def get(self, key: str) -> bytes:
        resp = self._client.get_object(Bucket=self.bucket, Key=key)
        try:
            return resp["Body"].read()
        finally:
            resp["Body"].close()

    def download(self, key: str, dest: Path):
        self._client.download_file(self.bucket, key, str(dest))

    def metadata(self, key: str) -> Resource:
        digest = digest_from_key(key)
        resp = self._client.head_object(Bucket=self.bucket, Key=key)
        meta = resp.get("Metadata", {})
        return Resource(
            key=key,
            digest=digest,
            size=resp.get("ContentLength", 0),
            mime_type=resp.get("ContentType"),
            original_name=meta.get("original_name"),
        )

    def put_file(self, key: str, path: Path, *, mime_type: Optional[str] = None) -> str:
        """Upload a file under an arbitrary (non-hash) key; returns the key."""
        if not mime_type:
            mime_type = mimetypes.guess_type(str(path))[0]
        with open(path, "rb") as f:
            self._client.upload_fileobj(f, self.bucket, key, ExtraArgs={"ContentType": mime_type})
        return key


def default_catalog() -> Catalog:
    """Catalog configured from MINIO_* environment variables."""
    return Catalog(parse_config())
