#include "ft_tracker/ekf.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {
constexpr double kHalfPi = 1.5707963267948966;
constexpr double kMinRadius = 0.1;
constexpr double kMaxRadius = 1.5;
}

RotatingArmorEkf::RotatingArmorEkf(const Parameters& params)
    : params_(params),
      x_(State::Zero()),
      P_(Covariance::Identity()),
      R_(Eigen::Matrix4d::Zero()),
      another_radius_(params.radius),
      height_difference_(0.0)
{
    //4*4矩阵
    for (int i = 0; i < 4; ++i) {
        R_(i, i) =
            params_.measurement_std(i) *
            params_.measurement_std(i);
    }
}

void RotatingArmorEkf::initialize(const Observation& measured){
    const double yaw = wrapAngle(measured(3));

    x_.setZero();
    //车心位置
    x_(0) = measured(0) - params_.radius * std::cos(yaw);
    x_(2) = measured(1) - params_.radius * std::sin(yaw);
    x_(4) = measured(2);
    x_(6) = yaw;
    x_(8) = params_.radius;

    another_radius_ = params_.radius;
    height_difference_ = 0.0;

    P_.setZero();
    P_.diagonal() <<
        0.01, 1.0,
        0.01, 1.0,
        0.01, 1.0,
        0.09, 25.0,
        0.0025;
}

void RotatingArmorEkf::predict(double dt){
    if (!std::isfinite(dt) || dt <= 0.0) {
        return;
    }

    Covariance F = Covariance::Identity();
    F(0, 1) = dt;
    F(2, 3) = dt;
    F(4, 5) = dt;
    F(6, 7) = dt;

    x_ = (F * x_).eval();
    //统一方向
    x_(6) = wrapAngle(x_(6));

    Eigen::Matrix<double, 9, 4> G =Eigen::Matrix<double, 9, 4>::Zero();
    for (int axis = 0; axis < 4; ++axis) {
        G(2 * axis, axis) = 0.5 * dt * dt;
        G(2 * axis + 1, axis) = dt;
    }

    const double linear_variance =params_.acceleration_std * params_.acceleration_std;
    const double angular_variance =params_.angular_acceleration_std *params_.angular_acceleration_std;
    Eigen::Vector4d variances;
    variances <<
        linear_variance,
        linear_variance,
        linear_variance,
        angular_variance;

    Covariance Q = G * variances.asDiagonal() * G.transpose();
    Q(8, 8) =params_.radius_noise_std *params_.radius_noise_std * dt;
    P_ = (F * P_ * F.transpose() + Q).eval();
}

RotatingArmorEkf::Observation RotatingArmorEkf::plate(int slot, double T) const{
    const double yaw =wrapAngle(x_(6) + x_(7) * T + slot * kHalfPi);
    // 0、2 为当前这对板，1、3 为另一对板。
    const bool same_pair = (slot % 2 == 0);
    const double radius =x_(8);

    Observation result;
    result(0) =x_(0) + x_(1) * T + radius * std::cos(yaw);
    result(1) =x_(2) + x_(3) * T + radius * std::sin(yaw);
    result(2) =x_(4) + x_(5) * T +(same_pair ? 0.0 : height_difference_);
    result(3) = yaw;
    return result;
}

RotatingArmorEkf::Observation RotatingArmorEkf::innovation(const Observation& measured) const{
    Observation residual = measured - plate(0);
    residual(3) = wrapAngle(residual(3));
    return residual;
}

bool RotatingArmorEkf::update(const Observation& measured){
    const double yaw = x_(6);
    const double radius = x_(8);

    Jacobian H = Jacobian::Zero();

    H(0, 0) = 1.0;
    H(1, 2) = 1.0;
    H(2, 4) = 1.0;
    H(3, 6) = 1.0;

    H(0, 6) = -radius * std::sin(yaw);
    H(1, 6) =  radius * std::cos(yaw);

    H(0, 8) = std::cos(yaw);
    H(1, 8) = std::sin(yaw);

    const Observation residual = innovation(measured);
    const Eigen::Matrix4d S = H * P_ * H.transpose() + R_;
    const Eigen::LDLT<Eigen::Matrix4d> solver(S);

    if (solver.info() != Eigen::Success ||
        !solver.isPositive() ||
        (solver.vectorD().array() <= 0.0).any()) {
        return false;
    }

    const Eigen::Matrix<double, 9, 4> K =solver.solve(H * P_).transpose();

    x_ += K * residual;
    x_(6) = wrapAngle(x_(6));

    const Covariance A = Covariance::Identity() - K * H;
    P_ = (A * P_ * A.transpose() +K * R_ * K.transpose()).eval();
    P_ = (0.5 * (P_ + P_.transpose())).eval();

    limitRadius();
    return true;
}

void RotatingArmorEkf::handleArmorJump(const Observation& measured,double max_position_error,int slot){
    const double old_height = x_(4);

    x_(4) = measured(2);

    if (slot % 2 != 0) {
        // 相邻板：两组板的身份交换。
        height_difference_ = old_height - measured(2);
    } 
    else {
        // 对面板：仍属于同一组。
        // 保留另一组板原先估计的绝对高度。
        height_difference_ += old_height - measured(2);
    }

    x_(6) = wrapAngle(measured(3));

    // 高度、相位、半径发生重新赋值，清除其旧相关项。
    for (int index : {4, 6, 8}) {
        P_.row(index).setZero();
        P_.col(index).setZero();
    }

    P_(4, 4) = R_(2, 2);
    P_(6, 6) = R_(3, 3);

    const Observation inferred = plate(0);

    if ((inferred.head<3>() - measured.head<3>()).norm() >
        max_position_error) {
        // 用新板重新估计车心。
        x_(0) = measured(0) - x_(8) * std::cos(x_(6));
        x_(2) = measured(1) - x_(8) * std::sin(x_(6));

        x_(1) = 0.0;
        x_(3) = 0.0;
        x_(5) = 0.0;

        for (int index = 0; index < 6; ++index) {
            P_.row(index).setZero();
            P_.col(index).setZero();
            P_(index, index) = (index % 2 == 0) ? 0.01 : 1.0;
        }
    }

    limitRadius();
}

const RotatingArmorEkf::State& RotatingArmorEkf::state() const
{
    return x_;
}

Eigen::Vector3d RotatingArmorEkf::center() const{
    return {x_(0),x_(2),x_(4) + height_difference_ * 0.5};
}

double RotatingArmorEkf::omega() const
{
    return x_(7);
}

void RotatingArmorEkf::limitRadius(){
    x_(8) = std::max(kMinRadius,std::min(kMaxRadius, x_(8)));
}

double RotatingArmorEkf::wrapAngle(double angle)
{
    return std::atan2(std::sin(angle), std::cos(angle));
}