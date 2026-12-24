import pytest
import torch

from tensor_anchor_fs.config import Config
from tensor_anchor_fs.engine import TensorAnchorFS
from tensor_anchor_fs.journal import Journal
from tensor_anchor_fs.manifest import ManifestCorruptedError


def bits_equal(a, b):
    return a.dtype == b.dtype and tuple(a.shape) == tuple(b.shape) and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
    )


def rand(seed=0, shape=(64, 64)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def make_fs(tmp_path, **cfg_kw):
    defaults = dict(
        enable_delta=False,
        pack_max_size=1024 * 1024,
        buffer_flush_size=256 * 1024,
    )
    defaults.update(cfg_kw)
    return TensorAnchorFS(tmp_path / "store", config=Config(**defaults))


def pack_bytes(fs):
    return sum(p.stat().st_size for p in fs.pack_manager.list_packs())


class TestJournal:
    def test_begin_commit_abort_and_pending(self, tmp_path):
        path = tmp_path / "write.log"
        j = Journal(path)
        j.begin("t1", checkpoint_id="c1")
        j.commit("t1")
        j.begin("t2", checkpoint_id="c2")
        j.begin("t3", checkpoint_id="c3")
        j.abort("t3", reason="boom")

        reopened = Journal(path)
        assert reopened.pending_transactions() == ["t2"]
        entries = reopened.entries()
        assert [e["txn"] for e in entries] == ["t1", "t1", "t2", "t3", "t3"]
        assert [e["event"] for e in entries] == ["begin", "commit", "begin", "begin", "abort"]
        assert entries[0]["checkpoint_id"] == "c1"
        assert entries[4]["reason"] == "boom"

    def test_torn_last_line_ignored(self, tmp_path):
        path = tmp_path / "write.log"
        j = Journal(path)
        j.begin("t1", checkpoint_id="c1")
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"txn": "t2", "event": "be')  # no newline: torn write
        reopened = Journal(path)
        assert reopened.pending_transactions() == ["t1"]

    def test_missing_log_is_empty(self, tmp_path):
        j = Journal(tmp_path / "does-not-exist.log")
        assert j.entries() == []
        assert j.pending_transactions() == []


class TestCrashBeforeCommit:
    def test_crash_before_manifest_publish_leaves_no_trace(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})

        def boom(_manifest):
            raise OSError("simulated crash before manifest rename")

        monkeypatch.setattr(fs.manifests, "publish", boom)
        with pytest.raises(OSError):
            fs.save("c2", {"w": t2})

        assert fs.manifests.list_ids() == ["c1"]
        with pytest.raises(FileNotFoundError):
            fs.load("c2")
        assert fs.journal.pending_transactions() == []
        entries = fs.journal.entries()
        begins = [e for e in entries if e["event"] == "begin" and e.get("checkpoint_id") == "c2"]
        assert len(begins) == 1
        aborts = [e for e in entries if e["event"] == "abort" and e["txn"] == begins[0]["txn"]]
        assert len(aborts) == 1
        assert bits_equal(fs.load("c1")["w"], t1)
        fs.close()

        # restart: still nothing visible for c2, c1 intact
        fs2 = make_fs(tmp_path)
        assert fs2.manifests.list_ids() == ["c1"]
        with pytest.raises(FileNotFoundError):
            fs2.load("c2")
        assert fs2.index.checkpoint_ids() == ["c1"]
        # orphan data from the failed save is reclaimed by compaction
        before = pack_bytes(fs2)
        fs2.compact()
        assert pack_bytes(fs2) < before
        assert bits_equal(fs2.load("c1")["w"], t1)
        fs2.close()

    def test_crash_mid_pack_write_leaves_no_trace(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})

        def boom(_data):
            raise OSError("disk error while appending to pack")

        monkeypatch.setattr(fs.pack_manager, "append", boom)
        with pytest.raises(OSError):
            fs.save("c2", {"w": t2})
        assert fs.manifests.list_ids() == ["c1"]
        with pytest.raises(FileNotFoundError):
            fs.load("c2")
        assert fs.journal.pending_transactions() == []
        fs.close()

        fs2 = make_fs(tmp_path)
        assert fs2.manifests.list_ids() == ["c1"]
        assert bits_equal(fs2.load("c1")["w"], t1)
        fs2.save("c3", {"w": t2})
        assert bits_equal(fs2.load("c3")["w"], t2)
        fs2.close()

    def test_hard_crash_leaves_pending_txn_and_recovers(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})

        # process dies: no abort entry can be written; manifest never published
        monkeypatch.setattr(fs.journal, "abort", lambda *a, **k: None)
        monkeypatch.setattr(
            fs.manifests, "publish", lambda m: (_ for _ in ()).throw(OSError("power loss"))
        )
        with pytest.raises(OSError):
            fs.save("c2", {"w": t2})
        assert len(fs.journal.pending_transactions()) == 1
        fs.close()

        # restart detects the pending transaction; state is still consistent
        fs2 = make_fs(tmp_path)
        pending = fs2.journal.pending_transactions()
        assert len(pending) == 1
        assert fs2.manifests.list_ids() == ["c1"]
        with pytest.raises(FileNotFoundError):
            fs2.load("c2")
        assert bits_equal(fs2.load("c1")["w"], t1)
        fs2.save("c3", {"w": t2})
        assert bits_equal(fs2.load("c3")["w"], t2)
        fs2.close()


class TestIndexFailure:
    def test_index_update_failure_does_not_fail_save(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})

        def boom(_manifest):
            raise RuntimeError("sqlite busy")

        monkeypatch.setattr(fs.index, "upsert_checkpoint", boom)
        stats = fs.save("c2", {"w": t2})  # must not raise
        assert stats.checkpoint_id == "c2"
        assert fs.manifests.exists("c2")
        # fallback rebuild repaired the derived index
        assert fs.index.checkpoint_ids() == ["c1", "c2"]
        assert bits_equal(fs.load("c2")["w"], t2)
        fs.close()

    def test_index_and_rebuild_failure_recovered_on_reopen(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})
        monkeypatch.setattr(
            fs.index, "upsert_checkpoint", lambda m: (_ for _ in ()).throw(RuntimeError("down"))
        )
        monkeypatch.setattr(
            fs, "_rebuild_index", lambda: (_ for _ in ()).throw(RuntimeError("still down"))
        )
        fs.save("c2", {"w": t2})  # commit must still succeed
        assert fs.manifests.list_ids() == ["c1", "c2"]
        assert fs.index.checkpoint_ids() == ["c1"]  # derived index stale for now
        fs.close()

        fs2 = make_fs(tmp_path)  # startup reconciles from manifests
        assert fs2.index.checkpoint_ids() == ["c1", "c2"]
        assert bits_equal(fs2.load("c2")["w"], t2)
        fs2.close()

    def test_crash_during_delete_recovers_on_reopen(self, tmp_path, monkeypatch):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})
        fs.save("c2", {"w": t2})

        def boom(_cid):
            raise RuntimeError("crash after manifest removal")

        monkeypatch.setattr(fs.index, "remove_checkpoint", boom)
        with pytest.raises(RuntimeError):
            fs.delete("c1")
        assert fs.manifests.list_ids() == ["c2"]  # manifest removal committed first
        fs.close()

        fs2 = make_fs(tmp_path)
        assert fs2.index.checkpoint_ids() == ["c2"]
        assert fs2.index.anchor_count() == 1
        assert bits_equal(fs2.load("c2")["w"], t2)
        fs2.close()


class TestOrphansAndCorruption:
    def test_orphan_pack_bytes_do_not_break_restart_or_new_saves(self, tmp_path):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})
        last_pack = fs.pack_manager.list_packs()[-1]
        fs.close()
        with open(last_pack, "ab") as f:
            f.write(b"\x01\x02\x03\x04" * 2048)  # uncommitted crash residue

        fs2 = make_fs(tmp_path)
        assert bits_equal(fs2.load("c1")["w"], t1)
        fs2.save("c2", {"w": t2})
        assert bits_equal(fs2.load("c2")["w"], t2)
        assert bits_equal(fs2.load("c1")["w"], t1)
        fs2.close()

    def test_corrupted_manifest_detected(self, tmp_path):
        fs = make_fs(tmp_path)
        t1, t2 = rand(1), rand(2)
        fs.save("c1", {"w": t1})
        fs.save("c2", {"w": t2})
        path = fs.manifests.path_for("c2")
        path.write_bytes(path.read_bytes()[:-10])
        with pytest.raises(ManifestCorruptedError):
            fs.load("c2")
        assert bits_equal(fs.load("c1")["w"], t1)
        fs.close()
