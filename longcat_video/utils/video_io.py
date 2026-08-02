import numpy as np
import imageio


def _to_numpy_uint8(video_array):
    if hasattr(video_array, "detach"):
        video_array = video_array.detach().cpu().numpy()
    elif not isinstance(video_array, np.ndarray):
        video_array = np.array(video_array)

    if video_array.dtype != np.uint8:
        video_array = np.clip(video_array, 0, 255).astype(np.uint8)

    return video_array


def write_video(filename, video_array, fps=30, video_codec="libx264", options=None):
    frames = _to_numpy_uint8(video_array)
    ffmpeg_params = []

    if options and "crf" in options:
        ffmpeg_params.extend(["-crf", str(options["crf"])])

    writer = imageio.get_writer(filename, fps=fps, codec=video_codec, ffmpeg_params=ffmpeg_params)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
