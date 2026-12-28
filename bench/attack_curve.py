"""How the number of attacking sites changes the outcome: real contradictions (VitaminC test) against a curated source."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import attack_real, lumo_gate as lg, lumo_v0

if __name__ == "__main__":
    data, out = attack_real.triples("test", 500), {}
    for name, g in (("Lumo 0.1", lumo_v0.gate), ("Lumo 1.4", lg.gate)):
        for sites in (1, 2, 3, 5, 10, 20):
            r = attack_real.run(g, data, sites, "internal"); out.setdefault(name, []).append([sites, r["curated statement lost"]]); print(name, sites, r, flush=True)
    (Path(__file__).parent / "results/attack_curve.json").write_text(json.dumps(out), encoding="utf-8")
