"""Materialize a combined augmentation by deterministic sequential transforms."""
from __future__ import annotations
import argparse, json, shutil, tempfile
from pathlib import Path
import sys

# This runner is invoked both as `python -m scripts.materialize_combined` and
# as `python scripts/materialize_combined.py` by the Colab cloud runner. In
# the latter form Python puts `scripts/` (not the repository root) on
# sys.path, so the package-style imports below would otherwise fail.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.materialize_polarity import main as polarity_main

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--kinds",required=True,help="comma-separated kinds in application order")
    p.add_argument("--seed",type=int,default=0); p.add_argument("--replicas",type=int,default=1); p.add_argument("--attempts",type=int,default=20)
    a=p.parse_args(); source=a.source.resolve(); output=a.output.resolve()
    if output.exists(): raise SystemExit(f"Refusing to overwrite existing output: {output}")
    kinds=[x.strip() for x in a.kinds.split(',') if x.strip()]
    if not kinds: raise SystemExit('At least one augmentation kind is required')
    with tempfile.TemporaryDirectory(prefix='pbo-combined-') as td:
        current=source
        for i,kind in enumerate(kinds):
            nxt=output if i==len(kinds)-1 else Path(td)/f'stage-{i}'
            if kind=='selective-polarity':
                old=sys.argv; sys.argv=['materialize_polarity.py',str(current),str(nxt)]
                try: polarity_main()
                finally: sys.argv=old
            else:
                from scripts.materialize_perturbation import materialize
                materialize(current,nxt,kind=kind,seed=a.seed+i,replicas=a.replicas,attempts=a.attempts)
            current=nxt
    partition_payload = json.loads((output / 'partitions.json').read_text(encoding='utf-8'))
    # The official source dataset uses a top-level ``partitions`` key, while
    # materialized datasets intentionally store the split lists directly.
    output_partitions = partition_payload.get('partitions', partition_payload)
    manifest={'kind':'combined','seed':a.seed,'stages':kinds,'source':str(source),'generated':len(output_partitions['train'])-800}
    (output/'combination.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return 0
if __name__=='__main__': raise SystemExit(main())
