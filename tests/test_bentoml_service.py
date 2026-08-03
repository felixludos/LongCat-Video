from __future__ import annotations

import pytest

import service


# --------------------------------------------------------------------------- #
# BentoML service definition
# --------------------------------------------------------------------------- #
def test_service_is_registered_bentoml_service():
    svc = service.LongCatAvatarService
    assert svc.name == "LongCatAvatarService"
    assert isinstance(svc, service.bentoml.Service)


def test_service_exposes_only_generate_api():
    svc = service.LongCatAvatarService
    assert list(svc.apis.keys()) == ["generate"]


def test_generate_api_input_spec_fields():
    spec = service.LongCatAvatarService.apis["generate"].input_spec
    fields = spec.model_fields
    assert list(fields.keys()) == [
        "audio",
        "image",
        "prompt",
        "resolution",
        "num_frames",
        "num_segments",
        "num_inference_steps",
        "text_guidance_scale",
        "audio_guidance_scale",
        "ref_img_index",
        "mask_frame_range",
        "crf",
        "seed",
    ]


def test_generate_api_input_required_fields():
    spec = service.LongCatAvatarService.apis["generate"].input_spec
    for name in ("audio", "image", "prompt"):
        assert spec.model_fields[name].is_required(), name


@pytest.mark.parametrize(
    ("field", "default"),
    [
        ("resolution", "480p"),
        ("num_frames", 93),
        ("num_segments", 0),
        ("num_inference_steps", 8),
        ("text_guidance_scale", 1.0),
        ("audio_guidance_scale", 1.0),
        ("ref_img_index", 10),
        ("mask_frame_range", 3),
        ("crf", 15),
        ("seed", 42),
    ],
)
def test_generate_api_input_defaults(field, default):
    spec = service.LongCatAvatarService.apis["generate"].input_spec
    assert spec.model_fields[field].default == default


def test_generate_api_resolution_is_literal_480p_720p():
    spec = service.LongCatAvatarService.apis["generate"].input_spec
    annotation = spec.model_fields["resolution"].annotation
    assert getattr(annotation, "__args__", None) == ("480p", "720p")


def test_generate_api_output_is_video_mp4():
    output_spec = service.LongCatAvatarService.apis["generate"].output_spec
    assert output_spec.media_type == "video/mp4"


# --------------------------------------------------------------------------- #
# Model meta / pure helpers
# --------------------------------------------------------------------------- #
def test_default_model_meta_is_avatar_v1_5():
    assert service.SAVE_FPS == 25
    assert service.AUDIO_STRIDE == 1
    assert service.MODEL_TYPE == "avatar-v1.5"


def test_resolve_model_meta_v1_5():
    assert service.resolve_model_meta("avatar-v1.5") == (25, 1)


def test_resolve_model_meta_v1_0():
    assert service.resolve_model_meta("avatar-v1.0") == (16, 2)


def test_resolve_model_meta_invalid_raises():
    with pytest.raises(ValueError, match="Unsupported MODEL_TYPE"):
        service.resolve_model_meta("avatar-v2.0")


@pytest.mark.parametrize(
    ("num_frames", "expected"),
    [
        (49, 49),
        (93, 93),
        (94, 93),
        (48, 45),
        (1, 1),
        (0, 1),
        (-5, 1),
    ],
)
def test_normalize_num_frames(num_frames, expected):
    assert service.normalize_num_frames(num_frames) == expected


@pytest.mark.parametrize(
    ("resolution", "expected"),
    [
        ("480p", (480, 832)),
        ("720p", (768, 1280)),
    ],
)
def test_resolution_to_size(resolution, expected):
    assert service.resolution_to_size(resolution) == expected


def test_resolution_to_size_invalid_raises():
    with pytest.raises(ValueError, match="Unsupported resolution"):
        service.resolution_to_size("1080p")


@pytest.mark.parametrize(
    ("duration", "num_frames", "save_fps", "num_cond_frames", "expected"),
    [
        (0.0, 93, 25, 13, 1),
        (4.0, 93, 25, 13, 2),
        (10.0, 93, 25, 13, 3),
        (120.0, 93, 25, 13, 38),
        (10.0, 49, 16, 13, 5),
    ],
)
def test_auto_calc_num_segments(duration, num_frames, save_fps, num_cond_frames, expected):
    result = service.auto_calc_num_segments(duration, num_frames, save_fps, num_cond_frames)
    assert result == expected
    assert result >= 1


def test_negative_prompt_is_defined():
    assert service.NEGATIVE_PROMPT
    assert service.NUM_COND_FRAMES == 13


# --------------------------------------------------------------------------- #
# client.py / avatar_common
# --------------------------------------------------------------------------- #
def test_client_parser_defaults():
    import client

    args = client.build_parser().parse_args(
        ["--audio", "a.mp3", "--image", "i.png", "--prompt", "hello"]
    )
    assert args.resolution == "480p"
    assert args.num_frames == 93
    assert args.num_segments == 0
    assert args.num_inference_steps == 8
    assert args.crf == 15
    assert args.seed == 42
    assert args.server == "http://localhost:3000"


def test_avatar_job_defaults():
    from avatar_common import AvatarJob

    job = AvatarJob(audio_key="a.wav", image_key="i.png", prompt="hi")
    assert job.bucket is None
    assert job.resolution == "480p"
    assert job.num_frames == 93
    assert job.num_segments == 0
    assert job.num_inference_steps == 8
    assert job.text_guidance_scale == 1.0
    assert job.audio_guidance_scale == 1.0
    assert job.ref_img_index == 10
    assert job.mask_frame_range == 3
    assert job.crf == 15
    assert job.seed == 42
