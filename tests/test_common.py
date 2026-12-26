"""Unit tests for EdgeSyncDAQ.utils.common."""

import time

import pytest

from EdgeSyncDAQ.utils.common import (
    MovingAverage,
    MovingAverageWithOutlierRejection,
    TimeKeeper,
    read_last_line_from,
    to_int16,
)


# ---------------------------------------------------------------- tail reader

def _write_lines(path, lines):
    with open(path, "wb") as f:
        for line in lines:
            f.write(line.encode() + b"\n")


def test_read_last_line_returns_last_line_of_big_file(tmp_path):
    path = tmp_path / "imu.csv"
    lines = ["ts,ax,ay,az,gx,gy,gz"] + [f"{i},{i},0,0,0,0,0" for i in range(20000)]
    _write_lines(path, lines)

    with open(path, "rb") as f:
        assert read_last_line_from(f) == lines[-1]


def test_read_last_line_works_with_small_block_size(tmp_path):
    path = tmp_path / "mag.csv"
    lines = ["ts,mx,my,mz"] + [f"{i},{i},1,2" for i in range(50)]
    _write_lines(path, lines)

    with open(path, "rb") as f:
        assert read_last_line_from(f, block_size=8) == lines[-1]


def test_read_last_line_skips_unfinished_last_line(tmp_path):
    path = tmp_path / "gps.csv"
    _write_lines(path, ["ts,lat,lon", "1,2,3"])
    with open(path, "ab") as f:
        f.write(b"2,4")  # recorder is still writing this line

    with open(path, "rb") as f:
        assert read_last_line_from(f) == "1,2,3"


def test_read_last_line_returns_header_when_only_header_is_complete(tmp_path):
    path = tmp_path / "bmp.csv"
    _write_lines(path, ["ts,temp,pressure"])

    with open(path, "rb") as f:
        assert read_last_line_from(f) == "ts,temp,pressure"


def test_read_last_line_raises_on_empty_file(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")

    with open(path, "rb") as f:
        with pytest.raises(IndexError):
            read_last_line_from(f)


def test_read_last_line_raises_on_single_line_without_newline(tmp_path):
    path = tmp_path / "partial.csv"
    path.write_bytes(b"ts,ax,ay")

    with open(path, "rb") as f:
        with pytest.raises(IndexError):
            read_last_line_from(f)


def test_read_last_line_does_not_read_the_whole_file(tmp_path):
    path = tmp_path / "imu.csv"
    _write_lines(path, [f"{i},{i},0,0,0,0,0" for i in range(100000)])
    size = path.stat().st_size
    assert size > 500_000

    class CountingFile:
        def __init__(self, handle):
            self._handle = handle
            self.bytes_read = 0

        def seek(self, offset, whence=0):
            return self._handle.seek(offset, whence)

        def tell(self):
            return self._handle.tell()

        def read(self, size=-1):
            data = self._handle.read(size)
            self.bytes_read += len(data)
            return data

    with open(path, "rb") as handle:
        counting = CountingFile(handle)
        line = read_last_line_from(counting)

    assert line.startswith("99999,")
    assert counting.bytes_read < size // 10


def test_read_last_line_keeps_utf8_text(tmp_path):
    path = tmp_path / "note.csv"
    _write_lines(path, ["h", "été"])

    with open(path, "rb") as f:
        assert read_last_line_from(f) == "été"


# ------------------------------------------------------------------ to_int16

@pytest.mark.parametrize(
    "high,low,expected",
    [
        (0x00, 0x00, 0),
        (0x00, 0x01, 1),
        (0x7F, 0xFF, 32767),
        (0x80, 0x00, -32768),
        (0xFF, 0xFF, -1),
        (0xFF, 0x00, -256),
    ],
)
def test_to_int16(high, low, expected):
    assert to_int16(high, low) == expected


# ------------------------------------------------------------- moving average

def test_moving_average_mean_of_window():
    avg = MovingAverage(size=3)
    for value in (1, 2, 3, 4):
        avg.update(value)
    assert avg.mean() == pytest.approx(3.0)


def test_moving_average_empty_returns_zero():
    assert MovingAverage(size=5).mean() == 0.0


def test_moving_average_without_rejection_accepts_everything():
    avg = MovingAverageWithOutlierRejection(size=10, use_outlier_rejection=False)
    assert avg.update(1.0) is True
    avg.update(1000.0)
    assert avg.update(1.0) is True


def test_outlier_rejection_keeps_normal_level():
    avg = MovingAverageWithOutlierRejection(size=50)
    for i in range(100):
        assert avg.update(1_000_000_000 + i) is True
    assert avg.reanchor_count == 0


def test_outlier_rejection_drops_a_spike():
    avg = MovingAverageWithOutlierRejection(size=50)
    for i in range(100):
        avg.update(1_000_000_000 + i)

    assert avg.update(1_000_000_000 + 1_000_000) is False
    # The good level is still accepted after the spike.
    assert avg.update(1_000_000_100) is True


def test_outlier_rejection_reanchors_after_a_clock_step():
    avg = MovingAverageWithOutlierRejection(
        size=50, max_consecutive_rejections=10
    )
    for i in range(100):
        avg.update(1_000_000_000 + i)

    new_level = 1_000_000_000 + 1_000_000
    results = [avg.update(new_level) for _ in range(10)]

    # The first values are rejected, the tenth one re-anchors the filter.
    assert results[:9] == [False] * 9
    assert results[9] is True
    assert avg.reanchor_count == 1
    # After the re-anchor the new level is the normal level.
    assert avg.update(new_level + 1) is True


# ------------------------------------------------------------------ TimeKeeper

def test_time_keeper_time_moves_forward():
    TimeKeeper.reset_anchor()
    first = TimeKeeper.get_time()
    time.sleep(0.01)
    second = TimeKeeper.get_time()
    assert second > first


def test_time_keeper_ns_matches_seconds():
    TimeKeeper.reset_anchor()
    seconds = TimeKeeper.get_time()
    nanos = TimeKeeper.get_time_ns()
    assert abs(nanos / 1e9 - seconds) < 1e-3


def test_time_keeper_anchor_matches_wall_clock():
    before = time.time()
    TimeKeeper.reset_anchor()
    after = time.time()
    assert before - 1.0 <= TimeKeeper.get_time() <= after + 1.0
