import json
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from tiangong_rehearsal.retarget.video_clock import container_ticks, episode_clock
from tiangong_rehearsal.retarget.v01_preview import video_decode_command


@pytest.fixture
def two_episodes(tmp_path):
    video = tmp_path/"videos"/"head"/"0-0.mp4"
    video.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=96x72:rate=30",
                    "-vf",r"setpts=(N+3*gte(N\,5))/(30*TB)","-frames:v","15","-vsync","vfr",
                    "-c:v","libx264","-bf","2","-threads","1",str(video)],check=True)
    meta = tmp_path/"meta"
    (meta/"episodes").mkdir(parents=True)
    (meta/"info.json").write_text(json.dumps({"video_path":"videos/{video_key}/{chunk_index}-{file_index}.mp4"}))
    # Reverse storage order. The second episode starts after six encoded frames.
    entries = [{"episode_id":key,"length":length,"videos/head/chunk_index":0,"videos/head/file_index":0,
                "videos/head/from_timestamp":start} for key,length,start in (("second",9,.3),("first",6,0.))]
    pq.write_table(pa.Table.from_pylist(entries),meta/"episodes"/"part.parquet")
    return dict(episode_id="second",shard=str(tmp_path),head_video=dict(path=str(video),camera="head"),source_frames=9)


def test_presentation_ticks_and_episode_boundary(two_episodes):
    video = two_episodes["head_video"]["path"]
    packets = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
        "-show_packets","-show_entries","packet=pts","-of","json",video]))["packets"]
    coded = np.array([int(p["pts"]) for p in packets])
    assert np.any(np.diff(coded)<0)  # B frames are stored in decode order.
    ticks, numerator, denominator = container_ticks(video)
    np.testing.assert_array_equal(ticks[:-1],np.sort(coded))
    assert np.ptp(np.diff(ticks))>0
    clock = episode_clock(two_episodes,source_first=42)
    fields, arrays = clock.segment(np.arange(42,51))
    np.testing.assert_array_equal(arrays["head_video_frame_index"],np.arange(6,15))
    np.testing.assert_array_equal(arrays["head_video_pts"],ticks[6:-1])
    assert fields["video_end_s"] == ticks[-1]*numerator/denominator
    for invalid in ([41,42],[49,51],[50,51]):
        with pytest.raises(ValueError):
            clock.segment(invalid)


def test_preview_pixels_match_sequential_decoding(two_episodes):
    path = two_episodes["head_video"]["path"]
    raw = subprocess.check_output(["ffmpeg","-v","error","-threads","2","-i",path,"-map","0:v:0",
        "-vsync","0","-pix_fmt","bgr24","-threads","1","-f","rawvideo","pipe:1"])
    size = 96*72*3
    assert len(raw)==15*size
    for start, count in ((0,3),(4,4),(6,9),(14,1)):
        assert subprocess.check_output(video_decode_command(path,start,count)) == raw[size*start:size*(start+count)]
