#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mps_simulator.hpp"

namespace py = pybind11;

PYBIND11_MODULE(qibotn_cpp, m) {
    m.doc() = "C++ MPS simulator for qibotn";

    py::class_<GateOp>(m, "GateOp")
        .def(py::init<>())
        .def_readwrite("n_qubits", &GateOp::n_qubits)
        .def_readwrite("site1", &GateOp::site1)
        .def_readwrite("site2", &GateOp::site2)
        .def_readwrite("matrix", &GateOp::matrix);

    m.def(
        "make_gate_1q",
        [](int site, const Eigen::Ref<const Mat>& mat) {
            return GateOp{1, site, 0, Mat(mat)};
        },
        py::arg("site"),
        py::arg("matrix")
    );

    m.def(
        "make_gate_2q",
        [](int site1, int site2, const Eigen::Ref<const Mat>& mat) {
            return GateOp{2, site1, site2, Mat(mat)};
        },
        py::arg("site1"),
        py::arg("site2"),
        py::arg("matrix")
    );

    py::class_<MPSSimulator>(m, "MPSSimulator")
        .def(
            py::init<int, int, double>(),
            py::arg("n_qubits"),
            py::arg("max_bond") = 0,
            py::arg("cutoff") = 1e-10
        )
        .def("apply_gate_1q", &MPSSimulator::apply_gate_1q, py::arg("site"), py::arg("gate"))
        .def("apply_gate_2q", &MPSSimulator::apply_gate_2q, py::arg("site1"), py::arg("site2"), py::arg("gate"))
        .def("apply_gates", &MPSSimulator::apply_gates, py::arg("ops"))
        .def("to_statevector", &MPSSimulator::to_statevector)
        .def("sample", &MPSSimulator::sample, py::arg("n_samples"), py::arg("seed") = 0)
        .def("expectation_pauli_string", &MPSSimulator::expectation_pauli_string, py::arg("operators"), py::arg("sites"))
        .def("expectation_pauli_sum", &MPSSimulator::expectation_pauli_sum, py::arg("operators"), py::arg("sites"), py::arg("coeffs"))
        .def_property_readonly("n_qubits", &MPSSimulator::n_qubits)
        .def_property_readonly("max_bond_dim", &MPSSimulator::max_bond_dim)
        .def_property_readonly("norm_estimate", &MPSSimulator::norm_estimate);

    m.def("gate_h", &MPSSimulator::gate_h);
    m.def("gate_x", &MPSSimulator::gate_x);
    m.def("gate_y", &MPSSimulator::gate_y);
    m.def("gate_z", &MPSSimulator::gate_z);
    m.def("gate_s", &MPSSimulator::gate_s);
    m.def("gate_t", &MPSSimulator::gate_t);
    m.def("gate_tdg", &MPSSimulator::gate_tdg);
    m.def("gate_sdg", &MPSSimulator::gate_sdg);
    m.def("gate_rx", &MPSSimulator::gate_rx, py::arg("theta"));
    m.def("gate_ry", &MPSSimulator::gate_ry, py::arg("theta"));
    m.def("gate_rz", &MPSSimulator::gate_rz, py::arg("theta"));
    m.def("gate_u3", &MPSSimulator::gate_u3, py::arg("theta"), py::arg("phi"), py::arg("lam"));
    m.def("gate_cnot", &MPSSimulator::gate_cnot);
    m.def("gate_cz", &MPSSimulator::gate_cz);
    m.def("gate_cu1", &MPSSimulator::gate_cu1, py::arg("theta"));
    m.def("gate_rzz", &MPSSimulator::gate_rzz, py::arg("theta"));
    m.def("gate_swap", &MPSSimulator::gate_swap);
    m.def("gate_iswap", &MPSSimulator::gate_iswap);
}
