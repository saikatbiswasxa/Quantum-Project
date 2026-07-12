"""
Quantum Gate Simulator using Qiskit
=====================================

A small, extensible simulator that lets you:
  1. Build a circuit gate-by-gate (single- and multi-qubit gates)
  2. Inspect the resulting statevector / unitary
  3. Run shot-based measurements on a simulated backend
  4. Visualize the circuit, statevector, and measurement histogram

Install dependencies first:
    pip install qiskit qiskit-aer matplotlib

Tested against Qiskit 1.x / qiskit-aer 0.14+.
"""

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, Operator
from qiskit.visualization import plot_histogram, plot_bloch_multivector
from qiskit_aer import AerSimulator

import matplotlib.pyplot as plt


class QuantumGateSimulator:
    """A thin wrapper around Qiskit that makes it easy to build a circuit
    gate-by-gate and inspect the state after each step."""

    def __init__(self, num_qubits: int, num_clbits: int = None):
        self.num_qubits = num_qubits
        self.num_clbits = num_clbits if num_clbits is not None else num_qubits
        self.circuit = QuantumCircuit(self.num_qubits, self.num_clbits)
        self.history = []  # log of applied gates, for display/debugging

    # ---------- Single-qubit gates ----------
    def h(self, qubit):
        self.circuit.h(qubit)
        self.history.append(f"H(q{qubit})")
        return self

    def x(self, qubit):
        self.circuit.x(qubit)
        self.history.append(f"X(q{qubit})")
        return self

    def y(self, qubit):
        self.circuit.y(qubit)
        self.history.append(f"Y(q{qubit})")
        return self

    def z(self, qubit):
        self.circuit.z(qubit)
        self.history.append(f"Z(q{qubit})")
        return self

    def s(self, qubit):
        self.circuit.s(qubit)
        self.history.append(f"S(q{qubit})")
        return self

    def t(self, qubit):
        self.circuit.t(qubit)
        self.history.append(f"T(q{qubit})")
        return self

    def rx(self, theta, qubit):
        self.circuit.rx(theta, qubit)
        self.history.append(f"RX({theta:.3f})(q{qubit})")
        return self

    def ry(self, theta, qubit):
        self.circuit.ry(theta, qubit)
        self.history.append(f"RY({theta:.3f})(q{qubit})")
        return self

    def rz(self, theta, qubit):
        self.circuit.rz(theta, qubit)
        self.history.append(f"RZ({theta:.3f})(q{qubit})")
        return self

    # ---------- Multi-qubit gates ----------
    def cx(self, control, target):
        self.circuit.cx(control, target)
        self.history.append(f"CNOT(c{control}->t{target})")
        return self

    def cz(self, control, target):
        self.circuit.cz(control, target)
        self.history.append(f"CZ(c{control},t{target})")
        return self

    def swap(self, q1, q2):
        self.circuit.swap(q1, q2)
        self.history.append(f"SWAP(q{q1},q{q2})")
        return self

    def ccx(self, c1, c2, target):
        self.circuit.ccx(c1, c2, target)
        self.history.append(f"Toffoli(c{c1},c{c2}->t{target})")
        return self

    # ---------- Measurement ----------
    def measure_all(self):
        self.circuit.measure(range(self.num_qubits), range(self.num_clbits))
        self.history.append("MEASURE ALL")
        return self

    # ---------- Inspection helpers ----------
    def statevector(self):
        """Return the exact statevector (no measurement collapse)."""
        # Statevector.from_instruction ignores classical registers/measure ops,
        # so this works even if measurements were already added.
        clean = self.circuit.remove_final_measurements(inplace=False)
        return Statevector.from_instruction(clean)

    def unitary(self):
        """Return the unitary matrix of the circuit (no measurements allowed)."""
        clean = self.circuit.remove_final_measurements(inplace=False)
        return Operator(clean)

    def run(self, shots=1024, seed=None):
        """Run shot-based sampling on the AerSimulator and return counts."""
        sim = AerSimulator(seed_simulator=seed)
        circ = self.circuit
        if not circ.clbits or "measure" not in [i.operation.name for i in circ.data]:
            circ = circ.copy()
            circ.measure(range(self.num_qubits), range(self.num_clbits))
        compiled = transpile(circ, sim)
        result = sim.run(compiled, shots=shots).result()
        return result.get_counts()

    def draw(self):
        return self.circuit.draw(output="text")

    def print_history(self):
        for i, step in enumerate(self.history, 1):
            print(f"{i:2d}. {step}")


def demo():
    print("=== Demo 1: Bell state (entanglement) ===")
    sim = QuantumGateSimulator(2)
    sim.h(0).cx(0, 1)
    print(sim.draw())
    sim.print_history()

    sv = sim.statevector()
    print("\nStatevector:", sv)
    print("Probabilities:", sv.probabilities_dict())

    counts = sim.run(shots=2000, seed=42)
    print("\nMeasurement counts (2000 shots):", counts)

    print("\n=== Demo 2: Single-qubit rotation + measurement ===")
    sim2 = QuantumGateSimulator(1)
    sim2.ry(1.0471975512, 0)  # ~60 degrees, biases toward |1>
    print(sim2.draw())
    sv2 = sim2.statevector()
    print("Probabilities:", sv2.probabilities_dict())
    counts2 = sim2.run(shots=2000, seed=1)
    print("Counts:", counts2)

    print("\n=== Demo 3: GHZ state on 3 qubits ===")
    sim3 = QuantumGateSimulator(3)
    sim3.h(0).cx(0, 1).cx(1, 2)
    print(sim3.draw())
    counts3 = sim3.run(shots=2000, seed=7)
    print("Counts:", counts3)

    # ---- Visualization (uncomment to display in a GUI / save to file) ----
    fig1 = plot_histogram(counts, title="Bell state measurement outcomes")
    fig1.savefig("bell_state_histogram.png", bbox_inches="tight")

    fig2 = plot_bloch_multivector(sim2.statevector())
    fig2.savefig("single_qubit_bloch.png", bbox_inches="tight")

    print("\nSaved: bell_state_histogram.png, single_qubit_bloch.png")


if __name__ == "__main__":
    demo()