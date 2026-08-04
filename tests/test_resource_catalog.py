from __future__ import annotations

import hashlib
import random
import string
from pathlib import Path

import pytest

from resource_catalog import (
    Catalog,
    default_catalog,
    digest_from_key,
    object_key,
    parse_config,
    sha256_of,
    sha256_of_file,
)

ENV = {
    "MINIO_ENDPOINT": "http://minio:9000",
    "MINIO_ACCESS_KEY": "access",
    "MINIO_SECRET_KEY": "secret",
    "MINIO_BUCKET": "bucket",
}


class FakeClient:
    """Minimal in-memory S3 client for exercising the catalog without a server."""

    class exceptions:
        class ClientError(Exception):
            def __init__(self, code):
                self.response = {"Error": {"Code": code}}

    def __init__(self):
        self.objects = {}
        self.head_calls = []
        self.put_calls = []
        self.upload_calls = []

    def head_object(self, **kwargs):
        self.head_calls.append(kwargs)
        key = kwargs["Key"]
        if key not in self.objects:
            raise self.exceptions.ClientError("404")
        obj = self.objects[key]
        return {
            "ContentLength": len(obj["Body"]),
            "ContentType": obj.get("ContentType"),
            "Metadata": obj.get("Metadata", {}),
        }

    def put_object(self, **kwargs):
        self.put_calls.append(kwargs)
        self.objects[kwargs["Key"]] = {
            "Body": kwargs["Body"],
            "ContentType": kwargs.get("ContentType"),
            "Metadata": kwargs.get("Metadata"),
        }

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):
        self.upload_calls.append((key, ExtraArgs))
        self.objects[key] = {
            "Body": fileobj.read(),
            "ContentType": (ExtraArgs or {}).get("ContentType"),
            "Metadata": (ExtraArgs or {}).get("Metadata"),
        }

    def get_object(self, **kwargs):
        obj = self.objects[kwargs["Key"]]

        class Body:
            def __init__(self, data):
                self._data = data

            def read(self):
                return self._data

            def close(self):
                pass

        return {"Body": Body(obj["Body"])}

    def download_file(self, bucket, key, filename):
        Path(filename).write_bytes(self.objects[key]["Body"])


def make_catalog():
    return Catalog(parse_config(ENV), client=FakeClient())


def random_digest() -> str:
    return "".join(random.choices(string.hexdigits.lower(), k=64))


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def test_sha256_of():
    data = b"hello world"
    assert sha256_of(data) == hashlib.sha256(data).hexdigest()


def test_sha256_of_file(tmp_path):
    path = tmp_path / "asset.bin"
    path.write_bytes(b"some bytes")
    assert sha256_of_file(path) == hashlib.sha256(b"some bytes").hexdigest()


def test_object_key_sharded_format():
    digest = random_digest()
    assert object_key(digest) == f"resource_catalog/{digest[:2]}/{digest}"


def test_digest_from_key_round_trip():
    digest = random_digest()
    assert digest_from_key(object_key(digest)) == digest


def test_object_key_prefixes_first_two_chars():
    digest = random_digest()
    assert object_key(digest).startswith(f"resource_catalog/{digest[:2]}/")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def test_parse_config():
    cfg = parse_config(ENV)
    assert cfg.endpoint == "http://minio:9000"
    assert cfg.access_key == "access"
    assert cfg.secret_key == "secret"
    assert cfg.bucket == "bucket"


def test_parse_config_strips_endpoint_trailing_slash():
    cfg = parse_config({**ENV, "MINIO_ENDPOINT": "http://minio:9000/"})
    assert cfg.endpoint == "http://minio:9000"


@pytest.mark.parametrize("name", ["MINIO_ENDPOINT", "MINIO_ACCESS_KEY", "MINIO_SECRET_KEY", "MINIO_BUCKET"])
def test_parse_config_missing_raises(name):
    with pytest.raises(ValueError, match=name):
        parse_config({k: v for k, v in ENV.items() if k != name})


def test_parse_config_empty_value_raises():
    with pytest.raises(ValueError, match="MINIO_BUCKET"):
        parse_config({**ENV, "MINIO_BUCKET": ""})


def test_default_catalog_reads_env(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)
    catalog = default_catalog()
    assert catalog.bucket == "bucket"
    assert catalog.endpoint == "http://minio:9000"


# --------------------------------------------------------------------------- #
# Catalog behaviour (mocked client)
# --------------------------------------------------------------------------- #
def test_store_bytes_returns_hash_key():
    catalog = make_catalog()
    key = catalog.store_bytes(b"content")
    assert key == object_key(sha256_of(b"content"))


def test_store_bytes_dedups_existing_content():
    catalog = make_catalog()
    catalog.store_bytes(b"content")
    catalog.store_bytes(b"content")
    assert len(catalog._client.put_calls) == 1
    assert len(catalog._client.head_calls) == 2


def test_store_bytes_sets_metadata():
    catalog = make_catalog()
    key = catalog.store_bytes(b"brand new", mime_type="text/plain", original_name="notes.txt")
    put_call = catalog._client.put_calls[0]
    assert put_call["Key"] == key
    assert put_call["ContentType"] == "text/plain"
    assert put_call["Metadata"] == {"original_name": "notes.txt"}


def test_store_file_uses_filename_as_original_name(tmp_path):
    catalog = make_catalog()
    path = tmp_path / "man.mp3"
    path.write_bytes(b"audio")
    key = catalog.store_file(path)
    assert key == object_key(sha256_of(b"audio"))
    _, extra_args = catalog._client.upload_calls[0]
    assert extra_args["Metadata"] == {"original_name": "man.mp3"}


def test_store_file_dedups(tmp_path):
    catalog = make_catalog()
    path = tmp_path / "man.mp3"
    path.write_bytes(b"audio")
    catalog.store_file(path)
    catalog.store_file(path)
    assert len(catalog._client.upload_calls) == 1


def test_get_round_trip():
    catalog = make_catalog()
    key = catalog.store_bytes(b"data")
    assert catalog.get(key) == b"data"


def test_download(tmp_path):
    catalog = make_catalog()
    key = catalog.store_bytes(b"data")
    dest = tmp_path / "out.bin"
    catalog.download(key, dest)
    assert dest.read_bytes() == b"data"


def test_exists():
    catalog = make_catalog()
    key = catalog.store_bytes(b"data")
    assert catalog.exists(key)
    assert not catalog.exists("resource_catalog/zz/" + "0" * 64)


def test_url():
    catalog = make_catalog()
    key = object_key(random_digest())
    assert catalog.url(key) == f"http://minio:9000/bucket/{key}"


def test_metadata():
    catalog = make_catalog()
    key = catalog.store_bytes(b"data", mime_type="audio/wav", original_name="clip.wav")
    resource = catalog.metadata(key)
    assert resource.key == key
    assert resource.digest == digest_from_key(key)
    assert resource.size == 4
    assert resource.mime_type == "audio/wav"
    assert resource.original_name == "clip.wav"


def test_put_file_arbitrary_key(tmp_path):
    catalog = make_catalog()
    path = tmp_path / "out.mp4"
    path.write_bytes(b"video")
    key = catalog.put_file("avatar_videos/job/out.mp4", path)
    assert key == "avatar_videos/job/out.mp4"
    assert catalog.get(key) == b"video"
