import csv
from pathlib import Path
p=Path("tesla_seven_event_evidence.csv")
with p.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
assert len(rows)==7 and len({(r["symbol"],r["event_date"]) for r in rows})==7
ready=[]
for r in rows:
    passed=all(r[k]=="TRUE" for k in ["pre_release_source_evidenced","same_eps_basis_confirmed","same_consensus_provider"])
    if passed and r["confirmed_actual_eps"] and r["historical_estimate_eps"]:
        ready.append(r)
with open("strict_eligible_events.csv","w",newline="",encoding="utf-8") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(ready)
print(f"Pilot events: {len(rows)}")
print(f"With dated estimate evidence: {sum(r['pre_release_source_evidenced']=='TRUE' for r in rows)}")
print(f"Strict eligible rows: {len(ready)}")
print("No model training until strict eligible rows have independently confirmed basis and timestamps.")
