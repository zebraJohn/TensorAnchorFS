import pytest

from tensor_anchor_fs.aggregator import AggregationWriter, Location
from tensor_anchor_fs.config import Config
from tensor_anchor_fs.packfile import PackfileManager


@pytest.fixture()
def packs_dir(tmp_path):
    d = tmp_path / "packs"
    d.mkdir()
    return d


class TestPackfileManager:
    def test_append_and_read_roundtrip(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config())
        loc1 = mgr.append(b"hello world")
        loc2 = mgr.append(b"second record")
        assert loc1[0] == loc2[0] == "pack_0001.dat"
        assert loc1[1] == 0 and loc1[2] == 11
        assert loc2[1] == 11 and loc2[2] == 13
        assert mgr.read(*loc1) == b"hello world"
        assert mgr.read(*loc2) == b"second record"
        mgr.close()

    def test_rotation_when_pack_full(self, packs_dir):
        cfg = Config(pack_max_size=100)
        mgr = PackfileManager(packs_dir, cfg)
        a = mgr.append(b"a" * 60)
        b = mgr.append(b"b" * 60)  # does not fit -> rotate
        c = mgr.append(b"c" * 30)  # fits in second pack
        assert a[0] == "pack_0001.dat"
        assert b[0] == "pack_0002.dat" and b[1] == 0
        assert c[0] == "pack_0002.dat" and c[1] == 60
        assert mgr.read(*a) == b"a" * 60
        assert mgr.read(*b) == b"b" * 60
        assert mgr.read(*c) == b"c" * 30
        mgr.close()

    def test_oversized_record_gets_own_pack(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config(pack_max_size=100))
        a = mgr.append(b"x" * 10)
        big = mgr.append(b"y" * 250)
        c = mgr.append(b"z" * 10)
        assert a[0] == "pack_0001.dat"
        assert big[0] == "pack_0002.dat" and big[1] == 0 and big[2] == 250
        assert c[0] == "pack_0003.dat"
        assert mgr.read(*big) == b"y" * 250
        mgr.close()

    def test_reopen_continues_appending(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config())
        a = mgr.append(b"12345")
        mgr.sync()
        mgr.close()

        mgr2 = PackfileManager(packs_dir, Config())
        b = mgr2.append(b"678")
        assert b[0] == a[0] and b[1] == 5
        assert mgr2.read(*a) == b"12345"
        assert mgr2.read(*b) == b"678"
        mgr2.close()

    def test_empty_pack_rotation_on_init(self, packs_dir):
        cfg = Config(pack_max_size=10)
        mgr = PackfileManager(packs_dir, cfg)
        a = mgr.append(b"x" * 10)
        mgr.close()
        mgr2 = PackfileManager(packs_dir, cfg)
        b = mgr2.append(b"y")
        assert b[0] == "pack_0002.dat" and b[1] == 0
        assert mgr2.read(*b) == b"y"
        mgr2.close()

    def test_per_tensor_mode_creates_one_pack_per_record(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config(), per_tensor=True)
        ids = [mgr.append(b"a" * 10)[0], mgr.append(b"b" * 20)[0], mgr.append(b"c")[0]]
        assert len(set(ids)) == 3
        assert ids == ["pack_0001.dat", "pack_0002.dat", "pack_0003.dat"]
        assert mgr.read(ids[0], 0, 10) == b"a" * 10
        assert mgr.read(ids[1], 0, 20) == b"b" * 20
        assert mgr.read(ids[2], 0, 1) == b"c"
        mgr.close()

    def test_pack_sizes_and_listing(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config(pack_max_size=50))
        mgr.append(b"a" * 30)
        mgr.append(b"b" * 40)
        mgr.sync()
        sizes = mgr.pack_sizes()
        assert sizes == {"pack_0001.dat": 30, "pack_0002.dat": 40}
        assert len(mgr.list_packs()) == 2
        mgr.close()

    def test_rejects_path_traversal(self, packs_dir):
        mgr = PackfileManager(packs_dir, Config())
        with pytest.raises(ValueError):
            mgr.read("../evil.dat", 0, 1)
        mgr.close()


class TestAggregationWriter:
    def test_no_records_returns_empty(self, packs_dir):
        w = AggregationWriter(PackfileManager(packs_dir, Config()), Config())
        assert w.finish() == {}

    def test_records_roundtrip_with_size_classes(self, packs_dir):
        cfg = Config(small_threshold=100, medium_threshold=300, buffer_flush_size=150)
        mgr = PackfileManager(packs_dir, cfg)
        w = AggregationWriter(mgr, cfg)
        records = {
            "s1": (b"small-one", 9, "zstd"),
            "s2": (b"small-two", 9, "none"),
            "m1": (b"m" * 200, 200, "zstd"),
            "l1": (b"L" * 400, 400, "none"),
            "s3": (b"tiny", 4, "zstd"),
        }
        for rid, (payload, raw_size, codec) in records.items():
            w.submit(rid, payload, codec, raw_size)
        locs = w.finish()
        assert set(locs) == set(records)
        for rid, (payload, _, codec) in records.items():
            loc = locs[rid]
            assert isinstance(loc, Location)
            assert loc.codec == codec
            assert loc.length == len(payload)
            assert mgr.read(loc.pack_id, loc.offset, loc.length) == payload
            assert loc.pack_id.startswith("pack_")

    def test_double_buffer_many_records(self, packs_dir):
        cfg = Config(buffer_flush_size=64)
        mgr = PackfileManager(packs_dir, cfg)
        w = AggregationWriter(mgr, cfg)
        expected = {}
        for i in range(50):
            payload = bytes([i]) * 32
            expected[f"r{i}"] = payload
            w.submit(f"r{i}", payload, "none", raw_size=32)
        locs = w.finish()
        assert len(locs) == 50
        for rid, payload in expected.items():
            loc = locs[rid]
            assert mgr.read(loc.pack_id, loc.offset, loc.length) == payload

    def test_aggregation_disabled_writes_one_pack_per_record(self, packs_dir):
        cfg = Config(enable_aggregation=False)
        mgr = PackfileManager(packs_dir, cfg, per_tensor=True)
        w = AggregationWriter(mgr, cfg)
        w.submit("a", b"aaaa", "none", raw_size=4)
        w.submit("b", b"bbbbbb", "none", raw_size=6)
        locs = w.finish()
        assert locs["a"].pack_id != locs["b"].pack_id
        assert locs["a"].offset == 0 and locs["b"].offset == 0
        assert mgr.read(locs["a"].pack_id, 0, 4) == b"aaaa"
        assert mgr.read(locs["b"].pack_id, 0, 6) == b"bbbbbb"

    def test_writer_errors_propagate_on_finish(self, packs_dir):
        cfg = Config(buffer_flush_size=10)
        mgr = PackfileManager(packs_dir, cfg)

        def boom(data):
            raise OSError("disk full")

        mgr.append = boom
        w = AggregationWriter(mgr, cfg)
        w.submit("a", b"hello", "none", raw_size=5)
        with pytest.raises(OSError, match="disk full"):
            w.finish()
