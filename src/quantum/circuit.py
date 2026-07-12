from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np


class QuantumCircuitSimulator:

    def run(self, angles):

        n_qubits = len(angles)

        qc = QuantumCircuit(n_qubits)

        for i, theta in enumerate(angles):

            qc.ry(theta, i)
            qc.rz(theta / 2, i)

        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)

        if n_qubits > 2:
            qc.cx(n_qubits - 1, 0)

        state = Statevector.from_instruction(qc)

        statevector = np.real(state.data)

        return statevector, qc