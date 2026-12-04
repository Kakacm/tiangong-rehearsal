"""Map an episode's observation ordinal to its encoded head-video frame and presentation time."""
from dataclasses import dataclass
from functools import lru_cache
from fractions import Fraction
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import pyarrow.parquet as pq


VERSION = "mp4_presentation_order_v1"


def _boxes(data):
    pos = 0
    while pos+8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        header = 8
        if length == 1:
            length, = struct.unpack_from(">Q", data, pos+8)
            header = 16
        if length == 0:
            length = len(data)-pos
        if length < header or pos+length > len(data):
            raise ValueError("invalid MP4 box length")
        yield kind, data[pos+header:pos+length]
        pos += length


def _movie(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        while stream.tell()+8 <= size:
            pos = stream.tell()
            length, kind = struct.unpack(">I4s", stream.read(8))
            if length == 1:
                length, = struct.unpack(">Q",stream.read(8))
            end = pos+length if length else size
            if end < stream.tell() or end > size:
                raise ValueError("invalid top-level MP4 length")
            if kind == b"moov":
                return memoryview(stream.read(end-stream.tell()))
            stream.seek(end)
    raise ValueError("missing MP4 movie header")


def _timing_table(data, signed=False):
    count, = struct.unpack_from(">I",data,4)
    pairs = np.frombuffer(data,">u4",count=count*2,offset=8).reshape(-1,2)
    values = pairs[:,1].view(">i4") if signed else pairs[:,1]
    return np.repeat(values.astype(np.int64),pairs[:,0].astype(np.int64))


@lru_cache(maxsize=6)
def container_ticks(filename):
    path = Path(filename)
    fields = "stream=time_base,nb_frames,start_pts,duration_ts"
    header = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
                "-show_entries",fields,"-of","json",str(path)]))["streams"][0]
    unit = Fraction(header["time_base"])
    count, begin, duration = (int(header[k]) for k in ("nb_frames","start_pts","duration_ts"))
    try:
        tracks = (dict(_boxes(t)) for k,t in _boxes(_movie(path)) if k == b"trak")
        for track in tracks:
            media = dict(_boxes(track[b"mdia"]))
            if media[b"hdlr"][8:12] == b"vide":
                break
        else:
            raise ValueError("missing MP4 video track")
        mdhd = media[b"mdhd"]
        scale, = struct.unpack_from(">I",mdhd,20 if mdhd[0] else 12)
        if unit != Fraction(1,scale):
            raise ValueError("track and demuxer time bases differ")
        if b"edts" in track:
            edits = dict(_boxes(track[b"edts"]))[b"elst"]
            entries, = struct.unpack_from(">I",edits,4)
            if entries != 1:
                raise ValueError("multiple edit intervals")
        table = dict(_boxes(dict(_boxes(media[b"minf"]))[b"stbl"]))
        deltas = _timing_table(table[b"stts"])
        if len(deltas) != count:
            raise ValueError("fragmented or incomplete time table")
        ticks = np.r_[0,np.cumsum(deltas[:-1])]
        if b"ctts" in table:
            ct = table[b"ctts"]
            ticks += _timing_table(ct,signed=bool(ct[0]))
        ticks.sort()
        ticks += begin-ticks[0]
    except (KeyError,ValueError,struct.error,IndexError):
        # ffprobe also handles fragmented movies and nontrivial edit lists.
        raw = subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_packets",
                    "-show_entries","packet=pts","-of","csv=p=0",str(path)])
        ticks = np.sort(np.array([int(line.split(b",")[0]) for line in raw.splitlines() if line.strip()],np.int64))
    edges = np.r_[ticks,begin+duration]
    if len(ticks)!=count or ticks[0]!=begin or np.any(np.diff(edges)<=0):
        raise ValueError(f"invalid presentation order or duration: {path}")
    edges.setflags(write=False)
    return edges,unit.numerator,unit.denominator


@lru_cache(maxsize=48)
def _episode_offsets(shard,camera):
    root = Path(shard)
    template = json.loads((root/"meta/info.json").read_text())["video_path"]
    group = {}
    prefix = "videos/"+camera+"/"
    chunk,file,start = [prefix+k for k in ("chunk_index","file_index","from_timestamp")]
    for p in sorted((root/"meta/episodes").rglob("*.parquet")):
        for row in pq.ParquetFile(p).read(columns=["episode_id","length",chunk,file,start]).to_pylist():
            if row[file] is not None:
                name = str(root/template.format(video_key=camera,chunk_index=row[chunk],file_index=row[file]))
                group.setdefault(name,[]).append((row[start],row["episode_id"],row["length"]))
    result = {}
    for name,rows in group.items():
        total = sum(n for _,_,n in rows)
        offset = 0
        for _,key,n in sorted(rows):
            if key in result:
                raise ValueError("duplicate source in camera metadata: "+key)
            result[key] = name,offset,n,total
            offset += n
    return result


@dataclass(frozen=True)
class EpisodeVideoClock:
    first_ordinal: int
    source_first: int
    ticks: np.ndarray
    numerator: int
    denominator: int

    def segment(self,frames):
        local = np.asarray(frames,dtype=np.int64)-self.source_first
        if not len(local) or local[0]<0 or local[-1]+1>=len(self.ticks) or np.any(np.diff(local)!=1):
            raise ValueError("segment lies outside the source video")
        ix = self.first_ordinal+local
        pts = self.ticks[local]
        return (dict(video_clock=VERSION,video_start_frame=int(ix[0]),video_end_frame_exclusive=int(ix[-1])+1,
                     video_start_s=float(pts[0])*self.numerator/self.denominator,
                     video_end_s=float(self.ticks[local[-1]+1])*self.numerator/self.denominator,
                     video_time_base=[self.numerator,self.denominator],source_first_frame=self.source_first),
                dict(head_video_frame_index=ix,head_video_pts=pts))


def episode_clock(source,source_first=0):
    video = source["head_video"]
    name, offset, n, total = _episode_offsets(source["shard"],video["camera"])[source["episode_id"]]
    if name!=video["path"] or n!=source["source_frames"]:
        raise ValueError("camera metadata refers to a different source episode")
    ticks,num,den = container_ticks(name)
    if len(ticks)!=total+1:
        raise ValueError(f"video frame count differs from concatenated episode lengths: {name}")
    return EpisodeVideoClock(offset,int(source_first),ticks[offset:offset+n+1],num,den)
