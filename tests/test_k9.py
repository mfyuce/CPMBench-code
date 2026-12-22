"""K9: plan dengesi ve 'cevrilmeyen senaryo ayni kalir' denetimi."""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pytest
from inject_offline import inject_scenario, make_plan
from mk_k9_plan import NEW, check, make
from test_realism import clean_scenario, dump


def test_plan_balanced_and_untouched_rows_same():
    base = [{"scenario_id": s, "attack_type": a, "attacker_ratio": r}
            for s, (a, r) in make_plan([f"s{i:05d}" for i in range(504)], 42).items()]
    new = make(base)
    assert new == make(base)
    assert set(Counter(r["attack_type"] for r in new).values()) == {63} and len({r["attack_type"] for r in new}) == 8
    assert Counter(r["attacker_ratio"] for r in new if r["attack_type"] == NEW) == {0.125: 21, 0.25: 21, 0.5: 21}
    old = {r["scenario_id"]: r for r in base}
    assert all(r == old[r["scenario_id"]] for r in new if r["attack_type"] != NEW)


def test_check_catches_change(tmp_path):
    plan = [{"scenario_id": "s00001", "attack_type": NEW}, {"scenario_id": "s00002", "attack_type": "ghost_vehicle"}]
    for s in ("s00001", "s00002"):
        f = dump(tmp_path / "clean", clean_scenario(s), s)
        inject_scenario(f, tmp_path / "a", "ghost_vehicle", 0.5, seed=1, no_truth=True)
        inject_scenario(f, tmp_path / "b", NEW if s == "s00001" else "ghost_vehicle", 0.5, seed=1, no_truth=True)
    check(plan, tmp_path / "a", tmp_path / "b")
    p = tmp_path / "b" / "s00002.jsonl"
    p.write_text(p.read_text() + "\n")
    with pytest.raises(SystemExit):
        check(plan, tmp_path / "a", tmp_path / "b")
