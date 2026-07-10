from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


class QuantumCircuitSimulator:

    def run(self, angles):

        n_qubits = len(angles)

        qc = QuantumCircuit(n_qubits)

        # Angle Encoding
        for i, theta in enumerate(angles):
            qc.ry(theta, i)

        # Entanglement
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)

        # Get quantum state
        state = Statevector.from_instruction(qc)

        return state.data.real, qc