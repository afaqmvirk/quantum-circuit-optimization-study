"""Rerun the pilot's conventional baseline with Toffoli structure kept, and add PyZX.

In the pilot, every Toffoli (CCX) was lowered to Clifford+T gates before Qiskit or tket ran.
This script rebuilds each adder from its recorded Qiskit constructor and wire order, with its
Toffolis intact, and runs these conventional pipelines:

  q3_flat_tket   the pilot baseline: Qiskit level 3 on the lowered circuit, then tket
  q3_ccx_tket    Qiskit level 3 started from the Toffoli-level circuit, then tket
  ccxopt_tket    Qiskit level 3 with CCX kept as a basis gate (optimize before lowering),
                 then lowering, Qiskit level 3 and tket
  ccxopt_rel     as ccxopt_tket, but each remaining compute/uncompute CCX pair whose middle uses
                 the pair's wires only as controls is lowered with relative-phase Toffolis (RCCX)
  pyzx_tket      PyZX full_reduce + extraction + basic_optimization on the level-3 input, then tket

PyZX is also run on all 12 pilot circuits. Every output is compared with the full unitary of the
pilot reference, allowing one global phase, at tolerance 1e-8.

Usage: python check.py   (packages: qiskit 2.6.2, pytket 2.18.5, pytket-qiskit 0.79.0, pyzx 0.10.8)
"""
import json
import math
import re
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyzx as zx
from pytket.circuit import OpType
from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
from pytket.passes import AutoRebase, FullPeepholeOptimise, SequencePass
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import RCCXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.arithmetic.adders import adder_ripple_c04, adder_ripple_v95

HERE = Path(__file__).resolve().parent
PILOT = HERE.parent
TOL = 1e-8
SEED = 17
BUILDERS = {"adder_ripple_c04": adder_ripple_c04, "adder_ripple_v95": adder_ripple_v95}
ONE_Q = {"h", "x", "y", "z", "s", "sdg", "t", "tdg"}
TKPASS = SequencePass([FullPeepholeOptimise(allow_swaps=False, target_2qb_gate=OpType.CX),
                       AutoRebase({OpType.TK1, OpType.CX}, allow_swaps=False)])


def from_gates(n, gates):
    qc = QuantumCircuit(n)
    for name, *args in gates:
        if name == "cx" or name in ONE_Q:
            getattr(qc, name)(*args)
        elif name == "u":
            q, th, ph, la = args
            qc.u(th * math.pi, ph * math.pi, la * math.pi, q)
        elif name in ("rx", "ry", "rz", "p"):
            q, a = args
            getattr(qc, name)(a * math.pi, q)
        else:
            raise ValueError(name)
    return qc


def residual(ref, qc):
    other = Operator(qc).data
    k = np.unravel_index(np.argmax(np.abs(ref)), ref.shape)
    phase = other[k] / ref[k]
    return float(np.max(np.abs(other - phase / abs(phase) * ref)))


def lower(qc, level=0, basis=("u", "cx")):
    return transpile(qc, basis_gates=list(basis), optimization_level=level, seed_transpiler=SEED,
                     approximation_degree=1.0, qubits_initially_zero=False)


def metrics(qc, ref):
    low = lower(qc)
    ops = low.count_ops()
    cx, oneq = ops.get("cx", 0), ops.get("u", 0)
    error = residual(ref, low)
    return {"cx": cx, "one_qubit": oneq, "total": cx + oneq, "depth": low.depth(),
            "cx_depth": low.depth(filter_function=lambda x: x.operation.num_qubits == 2),
            "residual": error, "verified": error <= TOL}


def cx_count(qc):
    return lower(qc).count_ops().get("cx", 0)


def tket(qc):
    tk = qiskit_to_tk(lower(qc))
    TKPASS.apply(tk)
    return tk_to_qiskit(tk)


def with_tket(qc):
    """Keep the better of a pipeline's output and that output after one tket pass."""
    return min((qc, tket(qc)), key=cx_count)


def relative_phase_pairs(qc):
    """Lower compute/uncompute CCX pairs as RCCX pairs where the relative phases cancel.

    Between two identical CCX gates, every instruction touching the pair's wires must use them only
    as CX/CCX controls or act diagonally on them, so it commutes with RCCX's diagonal phase."""
    idx = lambda q: qc.find_bit(q).index
    data = list(qc.data)
    paired = set()
    for i, inst in enumerate(data):
        if inst.operation.name != "ccx" or i in paired:
            continue
        wires = [idx(q) for q in inst.qubits]
        for j in range(i + 1, len(data)):
            other = data[j]
            ow = [idx(q) for q in other.qubits]
            if other.operation.name == "ccx" and ow == wires and j not in paired:
                paired.update((i, j))
                break
            touched = set(ow) & set(wires)
            if not touched:
                continue
            controls = set(ow[:-1]) if other.operation.name in ("cx", "ccx") else set()
            diagonal = other.operation.name in ("z", "s", "sdg", "t", "tdg", "rz", "p")
            if not (diagonal or touched <= controls):
                break
    out = QuantumCircuit(qc.num_qubits, global_phase=qc.global_phase)
    opened = {}
    for i, inst in enumerate(data):
        wires = [idx(q) for q in inst.qubits]
        if i in paired:
            key = tuple(wires)
            out.append(RCCXGate().inverse() if opened.get(key) else RCCXGate(), wires)
            opened[key] = not opened.get(key)
        else:
            out.append(inst.operation, wires)
    return out


def pyzx_reduce(qc):
    nam = lower(qc, basis=("h", "rz", "x", "cx"))
    graph = zx.Circuit.from_qasm(qasm2.dumps(nam)).to_graph()
    zx.full_reduce(graph)
    extracted = zx.basic_optimization(zx.extract_circuit(graph.copy()).to_basic_gates())
    return QuantumCircuit.from_qasm_str(extracted.to_basic_gates().to_qasm())


def gpt_best(case_id, condition, n, ref):
    rows = json.loads((PILOT / "gpt-5.6-sol" / f"{case_id}-{condition}.json").read_text(encoding="utf-8"))
    candidates = []
    for attempt in rows["attempts"]:
        if attempt.get("status") != "verified":
            continue
        lines = attempt["reply"]["content"].strip().splitlines()
        text = "\n".join(lines[1:-1]) if lines[0].startswith("```") else "\n".join(lines)
        gates = json.loads(text)
        candidates.append((metrics(from_gates(n, gates), ref), sum(g[0] in ("t", "tdg") for g in gates)))
    if not candidates:
        return None
    best, t_gates = min(candidates, key=lambda c: c[0]["cx"])
    return {**best, "t_gates": t_gates, "attempt_cx": [c[0]["cx"] for c in candidates]}


def main():
    cases = json.loads((PILOT / "cases.json").read_text(encoding="utf-8"))
    adders, pyzx_all = [], []
    for case in cases:
        n = case["n"]
        ref = Operator(from_gates(n, case["raw"]["gates"])).data
        level3 = from_gates(n, case["qiskit3"]["gates"])
        pyzx_out = with_tket(pyzx_reduce(level3))
        pyzx_all.append({"case": case["id"], "variant": case["variant"], "qiskit3_cx": case["qiskit3"]["cx"],
                         "tket_cx": case["tket"]["cx"], "pyzx_tket": metrics(pyzx_out, ref)})
        if case["family"] != "sdk_ripple_adders":
            continue
        match = re.match(r"(\w+)\((\d+), kind='(\w+)'\), wires=\[([\d, ]+)\]", case["variant"])
        builder, bits, kind = match.group(1), int(match.group(2)), match.group(3)
        wires = [int(w) for w in match.group(4).split(",")]
        ccx = QuantumCircuit(n)
        ccx.compose(BUILDERS[builder](bits, kind=kind), qubits=wires, inplace=True)
        ccx = lower(ccx, basis=("ccx", "cx", "x", "u"))
        assert residual(ref, ccx) <= TOL, "Toffoli-level rebuild differs from the pilot reference"
        optimized = lower(ccx, 3, basis=("ccx", "cx", "u"))
        relative = relative_phase_pairs(optimized)
        pipelines = {
            "q3_flat_tket": with_tket(level3),
            "q3_ccx_tket": with_tket(lower(ccx, 3)),
            "ccxopt_tket": with_tket(lower(optimized, 3)),
            "ccxopt_rel": with_tket(lower(relative, 3)),
            "pyzx_tket": pyzx_out,
        }
        adders.append({
            "case": case["id"], "variant": case["variant"], "qubits": n,
            "toffolis_in_qiskit_construction": ccx.count_ops().get("ccx", 0),
            "toffolis_after_ccx_level_optimization": optimized.count_ops().get("ccx", 0),
            "relative_phase_pairs": relative.count_ops().get("rccx", 0) // 2,
            "pilot_qiskit3_cx": case["qiskit3"]["cx"],
            "pipelines": {name: metrics(qc, ref) for name, qc in pipelines.items()},
            "gpt_5_6_sol": {cond: gpt_best(case["id"], cond, n, ref) for cond in ("raw", "qiskit3")},
        })
    packages = {p: version(p) for p in ("qiskit", "pytket", "pytket-qiskit", "pyzx", "numpy")}
    (HERE / "results.json").write_text(json.dumps({"packages": packages, "tolerance": TOL, "adders": adders,
                                                   "pyzx_all_circuits": pyzx_all}, indent=1) + "\n",
                                       encoding="utf-8")
    for row in adders:
        print(row["variant"], "| Toffolis", row["toffolis_in_qiskit_construction"], "->",
              row["toffolis_after_ccx_level_optimization"], "| relative-phase pairs", row["relative_phase_pairs"])
        for name, m in row["pipelines"].items():
            print(f"   {name:13s} CX {m['cx']:3d}  1q {m['one_qubit']:3d}  CX depth {m['cx_depth']:3d}  verified {m['verified']}")
        for cond, m in row["gpt_5_6_sol"].items():
            print(f"   gpt_{cond:9s} CX {m['cx']:3d}  1q {m['one_qubit']:3d}  CX depth {m['cx_depth']:3d}  T gates {m['t_gates']}")
    for row in pyzx_all:
        m = row["pyzx_tket"]
        print(f"{row['case']:36s} level 3 {row['qiskit3_cx']:3d}  tket {row['tket_cx']:3d}  PyZX+tket {m['cx']:3d}  verified {m['verified']}")


if __name__ == "__main__":
    main()
