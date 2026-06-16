#include "mps_simulator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

MPSSimulator::MPSSimulator(int n_qubits, int max_bond, double cutoff)
    : N_(n_qubits), max_bond_(max_bond), cutoff_(cutoff), orth_center_(-1) {
    if (N_ < 1) {
        throw std::invalid_argument("n_qubits must be >= 1");
    }

    bonds_.assign(N_ + 1, 1);
    tensors_.resize(N_);
    for (int i = 0; i < N_; ++i) {
        tensors_[i] = Mat::Zero(D, 1);
        tensors_[i](0, 0) = Complex(1.0, 0.0);
    }

    site_of_.resize(N_);
    qubit_at_.resize(N_);
    std::iota(site_of_.begin(), site_of_.end(), 0);
    std::iota(qubit_at_.begin(), qubit_at_.end(), 0);
}

Mat MPSSimulator::regroup_right(const Mat& T, int chi_L) {
    int chi_R = T.cols();
    Mat out(chi_L, D * chi_R);
    for (int a = 0; a < chi_L; ++a) {
        out.row(a).head(chi_R) = T.row(a * D);
        out.row(a).tail(chi_R) = T.row(a * D + 1);
    }
    return out;
}

Mat MPSSimulator::site_block(int site, int bit) const {
    int chi_L = bonds_[site];
    int chi_R = bonds_[site + 1];
    Mat block(chi_L, chi_R);
    const Mat& T = tensors_[site];
    for (int a = 0; a < chi_L; ++a) {
        block.row(a) = T.row(a * D + bit);
    }
    return block;
}

MPSSimulator::SVDResult MPSSimulator::svd_truncated(const Mat& M) const {
    Eigen::BDCSVD<Mat> svd(M, Eigen::ComputeThinU | Eigen::ComputeThinV);
    RVec S = svd.singularValues();
    Mat U = svd.matrixU();
    Mat Vt = svd.matrixV().adjoint();

    int rank = static_cast<int>(S.size());
    if (rank == 0) {
        throw std::runtime_error("SVD returned zero singular values");
    }

    if (cutoff_ > 0.0) {
        double s_max = S(0);
        while (rank > 1 && S(rank - 1) < cutoff_ * s_max) {
            --rank;
        }
    }
    if (max_bond_ > 0 && rank > max_bond_) {
        rank = max_bond_;
    }

    return {U.leftCols(rank), S.head(rank), Vt.topRows(rank), rank};
}

void MPSSimulator::left_canonize(int site) {
    int chi_R = bonds_[site + 1];
    Mat& T = tensors_[site];
    int m = T.rows();
    int n = T.cols();
    int k = std::min(m, n);

    Eigen::HouseholderQR<Mat> qr(T);
    Mat Q = qr.householderQ() * Mat::Identity(m, k);
    Mat R = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();

    tensors_[site] = Q;
    bonds_[site + 1] = k;

    if (site + 1 < N_) {
        int chi_R_next = bonds_[site + 2];
        Mat& T_next = tensors_[site + 1];
        Mat T_next_new(k * D, chi_R_next);
        for (int bit = 0; bit < D; ++bit) {
            Mat block_old(chi_R, chi_R_next);
            for (int a = 0; a < chi_R; ++a) {
                block_old.row(a) = T_next.row(a * D + bit);
            }
            Mat block_new = R * block_old;
            for (int a = 0; a < k; ++a) {
                T_next_new.row(a * D + bit) = block_new.row(a);
            }
        }
        tensors_[site + 1] = T_next_new;
    }
}

void MPSSimulator::right_canonize(int site) {
    int chi_L = bonds_[site];
    int chi_R = bonds_[site + 1];
    Mat T_right = regroup_right(tensors_[site], chi_L);
    Mat T_adj = T_right.adjoint();

    int m = T_adj.rows();
    int n = T_adj.cols();
    int k = std::min(m, n);

    Eigen::HouseholderQR<Mat> qr(T_adj);
    Mat Q_t = qr.householderQ() * Mat::Identity(m, k);
    Mat L = qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>().adjoint();
    Mat Q_right = Q_t.adjoint();

    Mat T_new(k * D, chi_R);
    for (int a = 0; a < k; ++a) {
        T_new.row(a * D) = Q_right.row(a).head(chi_R);
        T_new.row(a * D + 1) = Q_right.row(a).tail(chi_R);
    }

    tensors_[site] = T_new;
    bonds_[site] = k;

    if (site > 0) {
        Mat& T_prev = tensors_[site - 1];
        tensors_[site - 1] = T_prev * L;
        bonds_[site] = k;
    }
}

void MPSSimulator::move_orth_center(int target) {
    if (orth_center_ < 0) {
        for (int i = 0; i < target; ++i) {
            left_canonize(i);
        }
        for (int i = N_ - 1; i > target; --i) {
            right_canonize(i);
        }
        orth_center_ = target;
        return;
    }
    while (orth_center_ < target) {
        left_canonize(orth_center_);
        ++orth_center_;
    }
    while (orth_center_ > target) {
        right_canonize(orth_center_);
        --orth_center_;
    }
}

void MPSSimulator::apply_gate_1q(int site, const Eigen::Ref<const Mat>& gate) {
    if (site < 0 || site >= N_) {
        throw std::out_of_range("site out of range");
    }
    if (gate.rows() != D || gate.cols() != D) {
        throw std::invalid_argument("1q gate must be a 2x2 matrix");
    }

    int chi_L = bonds_[site];
    Mat& T = tensors_[site];
    for (int a = 0; a < chi_L; ++a) {
        T.middleRows(a * D, D) = gate * T.middleRows(a * D, D);
    }
}

void MPSSimulator::apply_gate_2q_nn(int site, const Eigen::Ref<const Mat>& gate) {
    if (gate.rows() != D * D || gate.cols() != D * D) {
        throw std::invalid_argument("2q gate must be a 4x4 matrix");
    }

    int chi_L = bonds_[site];
    int chi_M = bonds_[site + 1];
    int chi_R = bonds_[site + 2];

    const Mat& T_L = tensors_[site];
    const Mat& T_R = tensors_[site + 1];
    Mat T_R_right = regroup_right(T_R, chi_M);
    Mat theta = T_L * T_R_right;
    Mat theta_new(chi_L * D, D * chi_R);

    for (int a = 0; a < chi_L; ++a) {
        auto r0 = theta.row(a * D);
        auto r1 = theta.row(a * D + 1);
        auto b00 = r0.head(chi_R);
        auto b01 = r0.tail(chi_R);
        auto b10 = r1.head(chi_R);
        auto b11 = r1.tail(chi_R);

        for (int sp = 0; sp < D; ++sp) {
            for (int tp = 0; tp < D; ++tp) {
                int row_out = sp * D + tp;
                theta_new.row(a * D + sp).segment(tp * chi_R, chi_R) =
                    gate(row_out, 0) * b00 +
                    gate(row_out, 1) * b01 +
                    gate(row_out, 2) * b10 +
                    gate(row_out, 3) * b11;
            }
        }
    }

    auto svd = svd_truncated(theta_new);
    tensors_[site] = std::move(svd.U);
    bonds_[site + 1] = svd.rank;

    Mat T_R_new(svd.rank * D, chi_R);
    for (int mu = 0; mu < svd.rank; ++mu) {
        double s = svd.S(mu);
        T_R_new.row(mu * D) = s * svd.Vt.row(mu).head(chi_R);
        T_R_new.row(mu * D + 1) = s * svd.Vt.row(mu).tail(chi_R);
    }
    tensors_[site + 1] = T_R_new;
    bonds_[site + 2] = chi_R;
    orth_center_ = site + 1;
}

void MPSSimulator::apply_swap_nn(int site) {
    int chi_L = bonds_[site];
    int chi_M = bonds_[site + 1];
    int chi_R = bonds_[site + 2];

    Mat T_R_right = regroup_right(tensors_[site + 1], chi_M);
    Mat theta = tensors_[site] * T_R_right;
    for (int a = 0; a < chi_L; ++a) {
        theta.row(a * D).tail(chi_R).swap(theta.row(a * D + 1).head(chi_R));
    }

    auto svd = svd_truncated(theta);
    tensors_[site] = std::move(svd.U);
    bonds_[site + 1] = svd.rank;

    Mat T_R_new(svd.rank * D, chi_R);
    for (int mu = 0; mu < svd.rank; ++mu) {
        double s = svd.S(mu);
        T_R_new.row(mu * D) = s * svd.Vt.row(mu).head(chi_R);
        T_R_new.row(mu * D + 1) = s * svd.Vt.row(mu).tail(chi_R);
    }
    tensors_[site + 1] = T_R_new;
    bonds_[site + 2] = chi_R;
    orth_center_ = site + 1;
}

void MPSSimulator::apply_gate_2q(int site1, int site2, const Eigen::Ref<const Mat>& gate) {
    if (site1 == site2) {
        throw std::invalid_argument("sites must differ");
    }
    if (site1 < 0 || site1 >= N_ || site2 < 0 || site2 >= N_) {
        throw std::out_of_range("site out of range");
    }

    int s1 = std::min(site1, site2);
    int s2 = std::max(site1, site2);
    Mat g = gate;
    if (site1 > site2) {
        Mat g_perm(D * D, D * D);
        for (int a = 0; a < D; ++a) {
            for (int b = 0; b < D; ++b) {
                for (int c = 0; c < D; ++c) {
                    for (int d = 0; d < D; ++d) {
                        g_perm(a * D + b, c * D + d) = gate(b * D + a, d * D + c);
                    }
                }
            }
        }
        g = g_perm;
    }

    if (s2 - s1 == 1) {
        move_orth_center(s1);
        apply_gate_2q_nn(s1, g);
        return;
    }

    move_orth_center(s1);
    for (int i = s1; i < s2 - 1; ++i) {
        apply_swap_nn(i);
        int q_i = qubit_at_[i];
        int q_i1 = qubit_at_[i + 1];
        qubit_at_[i] = q_i1;
        qubit_at_[i + 1] = q_i;
        site_of_[q_i] = i + 1;
        site_of_[q_i1] = i;
    }
    apply_gate_2q_nn(s2 - 1, g);
}

void MPSSimulator::apply_gates(const std::vector<GateOp>& ops) {
    for (const auto& op : ops) {
        if (op.n_qubits == 1) {
            apply_gate_1q(site_of_[op.site1], op.matrix);
        } else if (op.n_qubits == 2) {
            apply_gate_2q(site_of_[op.site1], site_of_[op.site2], op.matrix);
        } else {
            throw std::invalid_argument("GateOp n_qubits must be 1 or 2");
        }
    }
}

Vec MPSSimulator::to_statevector() const {
    if (N_ >= static_cast<int>(8 * sizeof(std::size_t))) {
        throw std::overflow_error("statevector dimension overflows size_t");
    }

    Mat state = tensors_[0];
    for (int i = 1; i < N_; ++i) {
        int dim_so_far = state.rows();
        int chi_M = bonds_[i];
        int chi_R = bonds_[i + 1];
        Mat T_right = regroup_right(tensors_[i], chi_M);
        Mat contracted = state * T_right;
        Mat new_state(dim_so_far * D, chi_R);
        for (int idx = 0; idx < dim_so_far; ++idx) {
            for (int bit = 0; bit < D; ++bit) {
                new_state.row(idx * D + bit) = contracted.row(idx).segment(bit * chi_R, chi_R);
            }
        }
        state = new_state;
    }

    Vec sv = state.col(0);
    bool identity_perm = true;
    for (int i = 0; i < N_; ++i) {
        if (qubit_at_[i] != i) {
            identity_perm = false;
            break;
        }
    }
    if (identity_perm) {
        return sv;
    }

    std::size_t dim = std::size_t{1} << N_;
    Vec sv_perm(static_cast<Eigen::Index>(dim));
    #pragma omp parallel for schedule(static) if(dim >= 4096)
    for (std::size_t idx = 0; idx < dim; ++idx) {
        std::size_t new_idx = 0;
        for (int site = 0; site < N_; ++site) {
            std::size_t bit = (idx >> (N_ - 1 - site)) & 1U;
            int qubit = qubit_at_[site];
            new_idx |= bit << (N_ - 1 - qubit);
        }
        sv_perm(static_cast<Eigen::Index>(new_idx)) = sv(static_cast<Eigen::Index>(idx));
    }
    return sv_perm;
}

std::vector<std::string> MPSSimulator::sample(int n_samples, unsigned seed) const {
    MPSSimulator canon = *this;
    canon.move_orth_center(0);

    std::vector<Mat> regrouped(N_);
    for (int i = 0; i < N_; ++i) {
        regrouped[i] = regroup_right(canon.tensors_[i], canon.bonds_[i]);
    }

    std::vector<std::string> results(n_samples);
    #pragma omp parallel for schedule(dynamic) if(n_samples >= 16)
    for (int sample_id = 0; sample_id < n_samples; ++sample_id) {
        std::mt19937 rng(seed + static_cast<unsigned>(sample_id));
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        std::string bitstring(N_, '0');
        Eigen::RowVectorXcd R(1);
        R(0) = Complex(1.0, 0.0);

        for (int i = 0; i < N_; ++i) {
            int chi_R = canon.bonds_[i + 1];
            Eigen::RowVectorXcd V = R * regrouped[i];
            double p0 = V.head(chi_R).squaredNorm();
            double p1 = V.tail(chi_R).squaredNorm();
            double total = p0 + p1;
            double r = dist(rng) * total;

            if (r < p0) {
                bitstring[i] = '0';
                double norm = std::sqrt(p0 / total);
                R = norm > 1e-14 ? V.head(chi_R) / norm : V.head(chi_R).eval();
            } else {
                bitstring[i] = '1';
                double norm = std::sqrt(p1 / total);
                R = norm > 1e-14 ? V.tail(chi_R) / norm : V.tail(chi_R).eval();
            }
        }

        std::string logical_bitstring(N_, '0');
        for (int site = 0; site < N_; ++site) {
            logical_bitstring[canon.qubit_at_[site]] = bitstring[site];
        }
        results[sample_id] = std::move(logical_bitstring);
    }
    return results;
}

Complex MPSSimulator::pauli_element(char op, int bra_bit, int ket_bit) {
    char lower = static_cast<char>(std::tolower(static_cast<unsigned char>(op)));
    switch (lower) {
    case 'i':
        return bra_bit == ket_bit ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
    case 'x':
        return bra_bit != ket_bit ? Complex(1.0, 0.0) : Complex(0.0, 0.0);
    case 'y':
        if (bra_bit == 0 && ket_bit == 1) return Complex(0.0, -1.0);
        if (bra_bit == 1 && ket_bit == 0) return Complex(0.0, 1.0);
        return Complex(0.0, 0.0);
    case 'z':
        if (bra_bit != ket_bit) return Complex(0.0, 0.0);
        return bra_bit == 0 ? Complex(1.0, 0.0) : Complex(-1.0, 0.0);
    default:
        throw std::invalid_argument("unsupported Pauli operator");
    }
}

Complex MPSSimulator::expectation_pauli_string(
    const std::string& operators,
    const std::vector<int>& sites
) const {
    if (operators.size() != sites.size()) {
        throw std::invalid_argument("operators and sites must have the same length");
    }

    std::vector<char> op_by_site(N_, 'i');
    for (std::size_t k = 0; k < sites.size(); ++k) {
        int logical = sites[k];
        if (logical < 0 || logical >= N_) {
            throw std::out_of_range("observable site out of range");
        }
        int physical = site_of_[logical];
        if (op_by_site[physical] != 'i') {
            throw std::invalid_argument("observable has repeated sites");
        }
        op_by_site[physical] = operators[k];
    }

    Mat env = Mat::Ones(1, 1);
    for (int site = 0; site < N_; ++site) {
        int chi_R = bonds_[site + 1];
        Mat env_new = Mat::Zero(chi_R, chi_R);
        for (int bra = 0; bra < D; ++bra) {
            Mat T_bra = site_block(site, bra);
            for (int ket = 0; ket < D; ++ket) {
                Complex elem = pauli_element(op_by_site[site], bra, ket);
                if (std::abs(elem) == 0.0) {
                    continue;
                }
                Mat T_ket = site_block(site, ket);
                env_new += elem * (T_bra.adjoint() * env * T_ket);
            }
        }
        env = env_new;
    }
    return env(0, 0);
}

double MPSSimulator::expectation_pauli_sum(
    const std::vector<std::string>& operators,
    const std::vector<std::vector<int>>& sites,
    const std::vector<double>& coeffs
) const {
    if (operators.size() != sites.size() || operators.size() != coeffs.size()) {
        throw std::invalid_argument("operators, sites and coeffs must have equal length");
    }

    Complex total(0.0, 0.0);
    for (std::size_t i = 0; i < operators.size(); ++i) {
        total += coeffs[i] * expectation_pauli_string(operators[i], sites[i]);
    }
    return total.real();
}

int MPSSimulator::max_bond_dim() const {
    return *std::max_element(bonds_.begin(), bonds_.end());
}

double MPSSimulator::norm_estimate() const {
    Mat transfer = Mat::Ones(1, 1);
    for (int site = 0; site < N_; ++site) {
        int chi_R = bonds_[site + 1];
        Mat transfer_new = Mat::Zero(chi_R, chi_R);
        for (int bit = 0; bit < D; ++bit) {
            Mat T_bit = site_block(site, bit);
            transfer_new += T_bit.adjoint() * transfer * T_bit;
        }
        transfer = transfer_new;
    }
    return std::sqrt(std::abs(transfer(0, 0)));
}

Mat MPSSimulator::gate_h() {
    Mat m(2, 2);
    double s = 1.0 / std::sqrt(2.0);
    m << s, s, s, -s;
    return m;
}

Mat MPSSimulator::gate_x() {
    Mat m(2, 2);
    m << 0, 1, 1, 0;
    return m;
}

Mat MPSSimulator::gate_y() {
    Mat m(2, 2);
    m << 0, Complex(0, -1), Complex(0, 1), 0;
    return m;
}

Mat MPSSimulator::gate_z() {
    Mat m(2, 2);
    m << 1, 0, 0, -1;
    return m;
}

Mat MPSSimulator::gate_s() {
    Mat m(2, 2);
    m << 1, 0, 0, Complex(0, 1);
    return m;
}

Mat MPSSimulator::gate_t() {
    Mat m(2, 2);
    m << 1, 0, 0, std::exp(Complex(0, M_PI / 4.0));
    return m;
}

Mat MPSSimulator::gate_tdg() {
    Mat m(2, 2);
    m << 1, 0, 0, std::exp(Complex(0, -M_PI / 4.0));
    return m;
}

Mat MPSSimulator::gate_sdg() {
    Mat m(2, 2);
    m << 1, 0, 0, Complex(0, -1);
    return m;
}

Mat MPSSimulator::gate_rx(double theta) {
    Mat m(2, 2);
    double c = std::cos(theta / 2.0);
    double s = std::sin(theta / 2.0);
    m << c, Complex(0, -s), Complex(0, -s), c;
    return m;
}

Mat MPSSimulator::gate_ry(double theta) {
    Mat m(2, 2);
    double c = std::cos(theta / 2.0);
    double s = std::sin(theta / 2.0);
    m << c, -s, s, c;
    return m;
}

Mat MPSSimulator::gate_rz(double theta) {
    Mat m(2, 2);
    m << std::exp(Complex(0, -theta / 2.0)), 0,
         0, std::exp(Complex(0, theta / 2.0));
    return m;
}

Mat MPSSimulator::gate_u3(double theta, double phi, double lam) {
    Mat m(2, 2);
    double c = std::cos(theta / 2.0);
    double s = std::sin(theta / 2.0);
    m << c, -std::exp(Complex(0, lam)) * s,
         std::exp(Complex(0, phi)) * s,
         std::exp(Complex(0, phi + lam)) * c;
    return m;
}

Mat MPSSimulator::gate_cnot() {
    Mat m = Mat::Zero(4, 4);
    m(0, 0) = 1; m(1, 1) = 1; m(2, 3) = 1; m(3, 2) = 1;
    return m;
}

Mat MPSSimulator::gate_cz() {
    Mat m = Mat::Zero(4, 4);
    m(0, 0) = 1; m(1, 1) = 1; m(2, 2) = 1; m(3, 3) = -1;
    return m;
}

Mat MPSSimulator::gate_cu1(double theta) {
    Mat m = Mat::Identity(4, 4);
    m(3, 3) = std::exp(Complex(0, theta));
    return m;
}

Mat MPSSimulator::gate_rzz(double theta) {
    Mat m = Mat::Zero(4, 4);
    Complex plus = std::exp(Complex(0, theta / 2.0));
    Complex minus = std::conj(plus);
    m(0, 0) = minus;
    m(1, 1) = plus;
    m(2, 2) = plus;
    m(3, 3) = minus;
    return m;
}

Mat MPSSimulator::gate_swap() {
    Mat m = Mat::Zero(4, 4);
    m(0, 0) = 1; m(1, 2) = 1; m(2, 1) = 1; m(3, 3) = 1;
    return m;
}

Mat MPSSimulator::gate_iswap() {
    Mat m = Mat::Zero(4, 4);
    m(0, 0) = 1; m(1, 2) = Complex(0, 1); m(2, 1) = Complex(0, 1); m(3, 3) = 1;
    return m;
}
