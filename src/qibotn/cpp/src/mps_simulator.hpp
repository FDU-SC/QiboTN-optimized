#pragma once

#include <Eigen/Dense>
#include <complex>
#include <random>
#include <string>
#include <vector>

using Complex = std::complex<double>;
using Mat = Eigen::MatrixXcd;
using Vec = Eigen::VectorXcd;
using RVec = Eigen::VectorXd;

struct GateOp {
    int n_qubits;
    int site1;
    int site2;
    Mat matrix;
};

class MPSSimulator {
public:
    MPSSimulator(int n_qubits, int max_bond = 0, double cutoff = 1e-10);

    void apply_gate_1q(int site, const Eigen::Ref<const Mat>& gate);
    void apply_gate_2q(int site1, int site2, const Eigen::Ref<const Mat>& gate);
    void apply_gates(const std::vector<GateOp>& ops);

    Vec to_statevector() const;
    std::vector<std::string> sample(int n_samples, unsigned seed = 0) const;

    Complex expectation_pauli_string(
        const std::string& operators,
        const std::vector<int>& sites
    ) const;
    double expectation_pauli_sum(
        const std::vector<std::string>& operators,
        const std::vector<std::vector<int>>& sites,
        const std::vector<double>& coeffs
    ) const;

    int n_qubits() const { return N_; }
    int max_bond_dim() const;
    double norm_estimate() const;

    static Mat gate_h();
    static Mat gate_x();
    static Mat gate_y();
    static Mat gate_z();
    static Mat gate_s();
    static Mat gate_t();
    static Mat gate_tdg();
    static Mat gate_sdg();
    static Mat gate_rx(double theta);
    static Mat gate_ry(double theta);
    static Mat gate_rz(double theta);
    static Mat gate_u3(double theta, double phi, double lam);
    static Mat gate_cnot();
    static Mat gate_cz();
    static Mat gate_cu1(double theta);
    static Mat gate_rzz(double theta);
    static Mat gate_swap();
    static Mat gate_iswap();

private:
    static constexpr int D = 2;

    int N_;
    int max_bond_;
    double cutoff_;
    int orth_center_;

    // tensors_[i] shape: (bonds_[i] * D, bonds_[i + 1]) with the
    // physical index merged into rows as row = left_bond * D + bit.
    std::vector<Mat> tensors_;
    std::vector<int> bonds_;

    // Lazy SWAP routing tracks logical qubit locations in the MPS chain.
    std::vector<int> site_of_;
    std::vector<int> qubit_at_;

    void apply_gate_2q_nn(int site, const Eigen::Ref<const Mat>& gate);
    void apply_swap_nn(int site);

    void left_canonize(int site);
    void right_canonize(int site);
    void move_orth_center(int target);

    struct SVDResult {
        Mat U;
        RVec S;
        Mat Vt;
        int rank;
    };
    SVDResult svd_truncated(const Mat& M) const;

    Mat site_block(int site, int bit) const;

    static Mat regroup_right(const Mat& T, int chi_L);
    static Complex pauli_element(char op, int bra_bit, int ket_bit);
};
