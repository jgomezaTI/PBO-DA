"""Materialize a combined augmentation by deterministic sequential transforms."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
import sys

# This runner is invoked both as ``python -m scripts.materialize_combined`` and
# as ``python scripts/materialize_combined.py`` by the Colab cloud runner.  In
# the latter form Python puts ``scripts/`` (not the repository root) on
# sys.path, so the package-style imports below would otherwise fail.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.materialize_polarity import main as polarity_main

def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--kinds",required=True,help="comma-separated kinds in application order")
    p.add_argument("--seed",type=int,default=0); p.add_argument("--replicas",type=int,default=1); p.add_argument("--attempts",type=int,default=20)
    p.add_argument("--problem", choices=("CA", "MIS", "MVC"))
    a=p.parse_args(); source=a.source.resolve(); output=a.output.resolve()
    if output.exists(): raise SystemExit(f"Refusing to overwrite existing output: {output}")
    kinds=[x.strip() for x in a.kinds.split(',') if x.strip()]
    if not kinds: raise SystemExit('At least one augmentation kind is required')
    if kinds == ["selective-polarity", "constraint"]:
        if not a.problem or a.replicas != 1:
            raise SystemExit("Selective constraint requires --problem and one replica")
        from scripts.materialize_selective_constraint import materialize
        materialize(source, output, problem=a.problem, seed=a.seed, attempts=a.attempts)
        return 0
    # Keep intermediate stages in Drive so a disconnected Colab runtime can
    # resume from the last completed instance/stage instead of restarting.
    work_root = output.with_name(f'.{output.name}.partial')
    work_root.mkdir(parents=True, exist_ok=True)
    current=source
    for i,kind in enumerate(kinds):
        nxt=work_root/f'stage-{i}'
        if (nxt/'partitions.json').is_file():
            if kind == "selective-polarity":
                recipe_path = nxt / "polarity-recipe.json"
                if not recipe_path.is_file() or json.loads(recipe_path.read_text()).get("version") != 2:
                    raise ValueError(f"Incompatible legacy polarity stage: {nxt}")
            current=nxt
            continue
        if kind=='selective-polarity':
            import sys
            old=sys.argv; sys.argv=['materialize_polarity.py',str(current),str(nxt),'--seed',str(a.seed)]
            try: polarity_main()
            finally: sys.argv=old
        else:
            from scripts.materialize_perturbation import materialize
            materialize(current,nxt,kind=kind,seed=a.seed+i,replicas=a.replicas,attempts=a.attempts)
        current=nxt
    # Each stage materializer preserves its input train split and appends the
    # derived instances.  A combined thesis dataset must contain exactly one
    # final transformed instance per source train instance, not the originals
    # plus every intermediate stage.  The complete-chain names are obtained by
    # prepending the stage prefix at each step (the last stage is outermost).
    source_partitions = json.loads((source / 'partitions.json').read_text(encoding='utf-8'))
    source_partitions = source_partitions.get('partitions', source_partitions)
    source_train = list(source_partitions.get('train', []))
    prefixes = {'selective-polarity': 'polarity_',
                'constraint': 'aug0_', 'objective': 'aug0_', 'synthetic': 'aug0_'}
    full_prefix = ''.join(prefixes[kind] for kind in reversed(kinds))
    # Publish only after every stage has completed and been validated.
    if output.exists():
        raise SystemExit(f'Refusing to overwrite existing output: {output}')
    shutil.copytree(current, output)
    output_payload = json.loads((output / 'partitions.json').read_text(encoding='utf-8'))
    output_partitions = output_payload.get('partitions', output_payload)
    final_train = [f'{full_prefix}{name}' for name in source_train]
    missing = [name for name in final_train
               if not (output / 'instance' / name).is_file()
               or not (output / 'backbone' / f'{name}.backbone').is_file()]
    if missing:
        raise RuntimeError(f'Combined chain is incomplete: {len(missing)} final train instances missing')
    keep = set(final_train)
    for name in list(output_partitions.get('train', [])):
        if name in keep:
            continue
        (output / 'instance' / name).unlink(missing_ok=True)
        (output / 'backbone' / f'{name}.backbone').unlink(missing_ok=True)
    output_partitions['train'] = final_train
    (output / 'partitions.json').write_text(json.dumps(output_partitions, indent=2) + '\n', encoding='utf-8')
    manifest={'kind':'combined','seed':a.seed,'stages':kinds,'source':str(source),
              'source_train':len(source_train),'generated':len(final_train),
              'train':len(output_partitions['train']),
              'validation':len(output_partitions.get('validation', []))}
    (output/'combination.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return 0
if __name__=='__main__': raise SystemExit(main())

