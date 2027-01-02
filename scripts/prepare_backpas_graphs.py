"""Build BackPaS inputs from the exact partition manifest, with visible errors."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from backbone_pbo.backbone import read_backbone
from backbone_pbo.dataset.audit import load_partitions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--graph-type", choices=("literals", "variables"), default="literals")
    parser.add_argument("--limits", default="{}")
    args = parser.parse_args()

    # Import the pinned upstream graph implementation without modifying its checkout.
    sys.path.insert(0, str(args.upstream / "src"))
    import torch
    from get_bipartite_graph import get_standard_bipartite_graph

    torch.set_num_threads(1)
    limits = json.loads(args.limits)
    partitions = load_partitions(args.dataset / "partitions.json")
    names = [name for split in ("train", "validation")
             for name in partitions[split][:limits.get(split)]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate instances in selected partitions")
    destination = args.dataset / f"ml_dataset_{args.graph_type}"
    destination.mkdir(parents=True, exist_ok=True)
    print(f"GRAPH_PREPARATION_START {len(names)}", flush=True)
    for index, name in enumerate(names, 1):
        output = destination / (name + ".pkl")
        if not output.exists():
            try:
                graph = get_standard_bipartite_graph(str(args.dataset / "instance" / name), args.graph_type)
                variable_map = graph[1]
                labels = read_backbone(args.dataset / "backbone" / (name + ".backbone"), variable_map)
                target = torch.empty(len(variable_map), dtype=torch.long)
                for variable, position in variable_map.items():
                    target[position] = int(labels[variable])
                payload = {"bipartite_graph": graph, "target": target, "graph_type": args.graph_type}
                temporary = output.with_suffix(output.suffix + ".partial")
                with temporary.open("wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(temporary, output)
            except Exception as exc:
                raise RuntimeError(f"Graph conversion failed for {name}: {exc}") from exc
        if index == 1 or index % 25 == 0 or index == len(names):
            print(f"GRAPH_PREPARATION {index}/{len(names)} {name}", flush=True)


if __name__ == "__main__":
    main()
