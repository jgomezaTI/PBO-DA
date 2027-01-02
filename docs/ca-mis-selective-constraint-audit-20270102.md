# Selective polarity and constraint audit

## CA v7

The completed CA training used `CA-combined-selective-constraint-v7`.
The dataset has 800 training and 100 validation entries. Those counts do not
establish the validity of the transformations.

We compared source LPs in Drive's `CA/instance` with the corresponding
`aug0_polarity_` LPs in the v7 dataset. The 11 source names were selected
at positions 0, 80, 160, 240, 320, 400, 480, 560, 640, 720 and 799 of
the source training manifest. All 11 had zero coefficient sign changes.
Each sampled LP differed in only one line after whitespace normalization.
For example, instance 0 changed a constraint RHS from 1 to 2, instance 1
from 1 to 0, and instance 10 from 1 to 2. These samples contradict the
claimed selective polarity transformation.

The v7 training completed, but its metrics are not reportable for the
intended combination. The audit sampled 11 of 800 LPs and does not establish
the exact number affected. The original Drive data and results were preserved.

## MIS local partial

The running materializer was stopped after inspection showed that the
polarity LP matched the original line by line for the inspected instance,
while its labels had been inverted. The subsequent stage changed an edge
RHS from 1 to 0 instead of adding or removing an edge.
The partial was renamed
`datasets/MIS-official/INVALID-DO-NOT-TRAIN-MIS-combined-selective-constraint-20270102`.
The source `MIS-Full` was preserved.

## Corrected generator

The LP parser now handles case-insensitive section headers, named and unnamed
constraints, and spaced or implicit coefficients. Selective inversion changes
only the chosen variables and adjusts constraint RHS values and labels.
The combined generator certifies the constraint edit in the source coordinates
and then applies the selected variable substitutions. For MIS it adds or
removes exactly one edge and checks optimum preservation using Gurobi.
Validation and test files are copied unchanged. The version 2 generator
refuses incompatible partials and requires all 800 derived pairs.
The training runner rejects legacy selective-constraint manifests.

The LP substitution was checked in memory against all 800 local MIS source
instances and 3,157,065 constraints. This check did not generate or train a
new dataset. Full Gurobi certification and training of a corrected dataset
remain outstanding.
