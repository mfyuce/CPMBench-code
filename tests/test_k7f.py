"""K7f istatistikleri: elle hesaplanmis kucuk akis."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from k7f_cpm_stats import main, merge, stream_stats, summary


def test_hand_computed():
    a, b = ("a", "car"), ("b", "vru")
    m = [(0, [a]), (500, [a, b]), (1500, [a]), (2500, []), (20000, [a])]
    s = summary(merge([stream_stats(m)]))
    assert s["messages"] == 5 and s["outages"] == 1 and s["cpm_per_s"] == round(5 / 2.6, 3)     # 100 + 500 + 1000 + 1000 ms
    assert s["objects_per_cpm"] == 1.0 and s["share_0"] == 0.2 and s["classes"] == {"car": 0.8, "vru": 0.2}
    assert s["resend_median_s"] == 0.5 and s["resend_lt1s"] == 0.5 and s["reappear_share"] == round(1 / 3, 4)
    assert s["by_density"]["2"] == {"seconds": 1, "cpm_per_s": 2.0, "objects_per_s": 3.0}


def test_silent_seconds_counted_as_empty():
    s = summary(merge([stream_stats([(0, [(1, "car")]), (3000, [(1, "car")])])]))
    assert s["by_density"]["0"]["seconds"] == 2 and s["by_density"]["1"]["seconds"] == 2


def test_cpmbench_cli(tmp_path):
    from test_realism import clean_scenario, dump
    import inject_offline as I
    dump(tmp_path / "clean", clean_scenario())
    I.main(["--clean-dir", str(tmp_path / "clean"), "--out-dir", str(tmp_path / "d"), "--attack-type", "benign_only", "--ratio", "0", "--no-truth"])
    main(["--format", "cpmbench", "--data", str(tmp_path / "d"), "--only", "benign_only", "--out", str(tmp_path / "o.json")])
    s = json.loads((tmp_path / "o.json").read_text())
    assert abs(s["cpm_per_s"] - 10) < 0.01 and s["resend_median_s"] == 0.1 and s["classes"] == {"vehicle": 1.0}


def test_atcll_envelope_and_repeated_boundary(tmp_path):
    import gzip

    def line(t, ids):
        objs = [{"objectId": i, "classification": [{"objectClass": {"vehicleSubClass": 5}, "confidence": 9}]} for i in ids]
        return json.dumps({"cpm": {"managementContainer": {"referenceTime": t}, "cpmContainers": [
            {"containerId": 2, "containerData": {}}, {"containerId": 5, "containerData": {"perceivedObjects": objs}}]}}) + "\n"
    for name, ls in (("cpm_a_00h", [line(0, [1]), line(500, [1, 2])]), ("cpm_a_01h", [line(500, [1, 2]), line(900, [])])):
        with gzip.open(tmp_path / f"{name}.jsonl.gz", "wt") as f:
            f.writelines(ls)
    main(["--format", "atcll", "--data", str(tmp_path), "--out", str(tmp_path / "o.json")])
    s = json.loads((tmp_path / "o.json").read_text())
    assert s["messages"] == 3 and s["classes"] == {"5": 1.0} and s["station_hours"] == round(1000 / 3.6e6, 3)
