#pragma once

#include <Eigen/Core>

class RotatingArmorEkf {
public:
    // cx, vx, cy, vy, za, vz, yaw, omega, radius
    using State = Eigen::Matrix<double, 9, 1>;
    using Covariance = Eigen::Matrix<double, 9, 9>;
    using Observation = Eigen::Vector4d;
    using Jacobian = Eigen::Matrix<double, 4, 9>;

    struct Parameters {
        // 初始半径，后续由 EKF 更新。
        double radius = 0.25;

        double acceleration_std = 3.0;
        double angular_acceleration_std = 15.0;

        // 半径随机游走强度，单位 m / sqrt(s)。
        double radius_noise_std = 0.02;

        Eigen::Vector4d measurement_std{
            0.03, 0.03, 0.05, 0.15
        };
    };

    explicit RotatingArmorEkf(const Parameters& params);

    void initialize(const Observation& measured);
    void predict(double dt);
    bool update(const Observation& measured);

    // 正常关联时与当前板比较。
    Observation innovation(const Observation& measured) const;

    // 处理相邻装甲板换面。
    void handleArmorJump(const Observation& measured,double max_position_error,int slot);

    // 根据当前状态推算四块板。
    Observation plate(int slot, double T = 0.0) const;

    const State& state() const;
    Eigen::Vector3d center() const;
    double omega() const;

private:
    static double wrapAngle(double angle);
    void limitRadius();

    Parameters params_;
    State x_;
    Covariance P_;
    Eigen::Matrix4d R_;

    double another_radius_;
    double height_difference_;
};