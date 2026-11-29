#include "bonus/11_ekf.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace {
    constexpr double kHalfPi = 1.5707963267948966;
    bool nonnegativeFinite(double value) {
        return std::isfinite(value) && value >= 0.0;
    }
}
RotatingArmorEkf::RotatingArmorEkf(const Parameters& params)
    : params_(params),
      x_(State::Zero()),
      P_(Covariance::Identity()),
      R_(Eigen::Matrix4d::Zero())
{
    for (int i = 0; i < 4; ++i) {
        const double std = params_.measurement_std(i);
        R_(i, i) = std * std;
    }
}
int RotatingArmorEkf::normalizeSlot(int slot) {
    return ((slot % 4) + 4) % 4;
}
double RotatingArmorEkf::wrapAngle(double angle) {
    return std::atan2(std::sin(angle), std::cos(angle));
}
void RotatingArmorEkf::limitRadius(State& state) const {
    state(R1) = std::max(params_.min_radius,std::min(params_.max_radius, state(R1)));
    state(R2) = std::max(params_.min_radius,std::min(params_.max_radius, state(R2)));
}
void RotatingArmorEkf::initialize(const Observation& measured) {
    x_.setZero();
    x_(R1) = params_.radius_1;
    x_(R2) = params_.radius_2;
    limitRadius(x_);
    //初始化时，把第一次看到的板定义为固定板位 0。
    x_(THETA) = wrapAngle(measured(3));
    x_(CX) = measured(0) -x_(R1) * std::cos(x_(THETA));
    x_(CY) = measured(1) -x_(R1) * std::sin(x_(THETA));
    x_(Z1) = measured(2);
    //第二对尚未观测，先使用初始高度差。
    x_(Z2) = measured(2) +params_.initial_height_difference;
    P_.setZero();
    const double center_variance =params_.initial_center_std *params_.initial_center_std;
    const double radius_variance =params_.initial_radius_std *params_.initial_radius_std;
    const double unseen_height_variance =params_.initial_unseen_height_std *params_.initial_unseen_height_std;
    P_(CX, CX) = center_variance;
    P_(CY, CY) = center_variance;
    P_(Z1, Z1) = R_(2, 2);
    //z2 初值由 z1 加上未知高度差得到，
    //保留两者共有的初始高度误差。
    P_(Z2, Z2) = R_(2, 2) + unseen_height_variance;
    P_(Z1, Z2) = R_(2, 2);
    P_(Z2, Z1) = R_(2, 2);
    P_(THETA, THETA) = R_(3, 3);
    P_(VX, VX) = 1.0;
    P_(VY, VY) = 1.0;
    P_(VZ, VZ) = 0.25;
    P_(OMEGA, OMEGA) = 25.0;
    P_(R1, R1) = radius_variance;
    P_(R2, R2) = radius_variance;
    initialized_ = true;
}
void RotatingArmorEkf::predict(double dt) {
    Covariance F = Covariance::Identity();
    F(CX, VX) = dt;
    F(CY, VY) = dt;
    // 车体竖直移动时，两对装甲板一起升降。
    F(Z1, VZ) = dt;
    F(Z2, VZ) = dt;
    F(THETA, OMEGA) = dt;
    x_ = (F * x_).eval();
    x_(THETA) = wrapAngle(x_(THETA));
    //四个随机加速度：ax、ay、az、角加速度。
    Eigen::Matrix<double, 11, 4> G =Eigen::Matrix<double, 11, 4>::Zero();
    const double half_dt2 = 0.5 * dt * dt;
    G(CX, 0) = half_dt2;
    G(VX, 0) = dt;
    G(CY, 1) = half_dt2;
    G(VY, 1) = dt;
    //相同的竖直加速度作用于两对高度。
    G(Z1, 2) = half_dt2;
    G(Z2, 2) = half_dt2;
    G(VZ, 2) = dt;
    G(THETA, 3) = half_dt2;
    G(OMEGA, 3) = dt;
    const double linear_variance =params_.acceleration_std *params_.acceleration_std;
    const double angular_variance =params_.angular_acceleration_std *params_.angular_acceleration_std;
    Eigen::Vector4d variances;
    variances <<
        linear_variance,
        linear_variance,
        linear_variance,
        angular_variance;
    Covariance Q =G * variances.asDiagonal() * G.transpose();
    const double radius_variance =params_.radius_noise_std *params_.radius_noise_std * dt;
    Q(R1, R1) += radius_variance;
    Q(R2, R2) += radius_variance;
    // 高度差 d = z2 - z1 的随机游走。
    // z1 -= delta_d/2，z2 += delta_d/2，
    // 这项噪声本身不改变两对高度的中点。
    const double difference_variance =params_.height_difference_noise_std *params_.height_difference_noise_std * dt;
    Q(Z1, Z1) += 0.25 * difference_variance;
    Q(Z2, Z2) += 0.25 * difference_variance;
    Q(Z1, Z2) -= 0.25 * difference_variance;
    Q(Z2, Z1) -= 0.25 * difference_variance;
    P_ = (F * P_ * F.transpose() + Q).eval();
    //让协方差矩阵 P_ 恢复对称
    P_ = (0.5 * (P_ + P_.transpose())).eval();
}
RotatingArmorEkf::Observation RotatingArmorEkf::plate(int slot, double T) const{
    slot = normalizeSlot(slot);
    const bool pair_1 = (slot % 2 == 0);
    const double radius = pair_1 ? x_(R1) : x_(R2);
    const double height = pair_1 ? x_(Z1) : x_(Z2);
    const double angle = wrapAngle(x_(THETA) + x_(OMEGA) * T + slot * kHalfPi);
    Observation result;
    result(0) =x_(CX) + x_(VX) * T + radius * std::cos(angle);
    result(1) =x_(CY) + x_(VY) * T + radius * std::sin(angle);
    result(2) = height + x_(VZ) * T;
    result(3) = angle;
    return result;
}
RotatingArmorEkf::Observation RotatingArmorEkf::innovation(const Observation& measured, int slot) const{
    Observation residual = measured - plate(slot);
    residual(3) = wrapAngle(residual(3));
    return residual;
}
RotatingArmorEkf::Jacobian RotatingArmorEkf::observationJacobian(int slot) const {
    slot = normalizeSlot(slot);
    const bool pair_1 = (slot % 2 == 0);
    const int height_index = pair_1 ? Z1 : Z2;
    const int radius_index = pair_1 ? R1 : R2;
    const double angle =x_(THETA) + slot * kHalfPi;
    const double radius = x_(radius_index);
    Jacobian H = Jacobian::Zero();
    H(0, CX) = 1.0;
    H(1, CY) = 1.0;
    H(2, height_index) = 1.0;
    H(3, THETA) = 1.0;
    H(0, THETA) = -radius * std::sin(angle);
    H(1, THETA) =  radius * std::cos(angle);
    H(0, radius_index) = std::cos(angle);
    H(1, radius_index) = std::sin(angle);
    return H;
}
bool RotatingArmorEkf::update(const Observation& measured, int slot){
    if (!initialized_ || !measured.allFinite()) {
        return false;
    }
    const Jacobian H = observationJacobian(slot);
    const Observation residual = innovation(measured, slot);
    Eigen::Matrix4d S =H * P_ * H.transpose() + R_;
    S = (0.5 * (S + S.transpose())).eval();
    if (!S.allFinite() || !residual.allFinite()) {
        return false;
    }
    Eigen::LDLT<Eigen::Matrix4d> solver(S);
    if (solver.info() != Eigen::Success ||(solver.vectorD().array() <= 0.0).any()) {
        return false;
    }
    // 解 S * X = H * P，避免直接求逆。
    const Eigen::Matrix<double, 4, 11> solved =solver.solve(H * P_);
    if (solver.info() != Eigen::Success ||!solved.allFinite()) {
        return false;
    }
    const Eigen::Matrix<double, 11, 4> K =solved.transpose();
    State next_x = x_ + K * residual;
    next_x(THETA) = wrapAngle(next_x(THETA));
    const Covariance A =Covariance::Identity() - K * H;
    Covariance next_P =A * P_ * A.transpose() + K * R_ * K.transpose();
    next_P = (0.5 * (next_P + next_P.transpose())).eval();
    if (!next_x.allFinite() || !next_P.allFinite()) {
        return false;
    }
    limitRadius(next_x);
    x_ = next_x;
    P_ = next_P;
    return true;
}
Eigen::Vector3d RotatingArmorEkf::center(double T) const {
    return {
        x_(CX) + x_(VX) * T,
        x_(CY) + x_(VY) * T,
        0.5 * (x_(Z1) + x_(Z2)) + x_(VZ) * T
    };
}
const RotatingArmorEkf::State& RotatingArmorEkf::state() const {
    return x_;
}
void RotatingArmorEkf::rebaseSlot(int slot) {
    slot = normalizeSlot(slot);
    if (slot == 0) {
        return;
    }
    // 新的基准角指向原来的 slot 板位
    x_(THETA) = wrapAngle(x_(THETA) + slot * kHalfPi);
    // 相邻板成为新的 0 号板，需要交换两组参数
    if (slot % 2 != 0) {
        std::swap(x_(R1), x_(R2));
        std::swap(x_(Z1), x_(Z2));
        // 同步交换协方差的行、列
        P_.row(R1).swap(P_.row(R2));
        P_.col(R1).swap(P_.col(R2));
        P_.row(Z1).swap(P_.row(Z2));
        P_.col(Z1).swap(P_.col(Z2));
    }
}