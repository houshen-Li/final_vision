#pragma once
#include <Eigen/Core>
class RotatingArmorEkf {
public:
    // [cx, cy, z1, z2, theta, vx, vy, vz, omega, r1, r2]
    using State = Eigen::Matrix<double, 11, 1>;
    using Covariance = Eigen::Matrix<double, 11, 11>;
    // [armor_x, armor_y, armor_z, armor_yaw]
    using Observation = Eigen::Vector4d;
    using Jacobian = Eigen::Matrix<double, 4, 11>;
    struct Parameters {
        // 两对装甲板半径初值，单位 m。
        double radius_1 = 0.25;
        double radius_2 = 0.30;
        double min_radius = 0.10;
        double max_radius = 1.20;
        // 未观察到第二对时使用：z2 - z1。
        double initial_height_difference = 0.0;
        // 过程噪声标准差。
        double acceleration_std = 3.0;
        double angular_acceleration_std = 9.0;
        double radius_noise_std = 0.02;
        // 高度差缓慢变化的随机游走，单位 m/sqrt(s)。
        double height_difference_noise_std = 0.005;
        // x、y、z、yaw 的测量标准差。
        Eigen::Vector4d measurement_std =Eigen::Vector4d(0.10, 0.10, 0.10, 0.15);
        // 初始不确定度。
        double initial_center_std = 0.20;
        double initial_unseen_height_std = 0.15;
        double initial_radius_std = 0.08;
    };
    explicit RotatingArmorEkf(const Parameters& params);
    void initialize(const Observation& measured);
    void predict(double dt);
    Observation plate(int slot, double T = 0.0) const;
    Observation innovation(const Observation& measured,int slot = 0) const;
    bool update(const Observation& measured, int slot = 0);
    Eigen::Vector3d center(double T = 0.0) const;
    const State& state() const;
    static double wrapAngle(double angle);
    void rebaseSlot(int slot);
private:
    enum StateIndex {
        CX = 0,
        CY = 1,
        Z1 = 2,
        Z2 = 3,
        THETA = 4,
        VX = 5,
        VY = 6,
        VZ = 7,
        OMEGA = 8,
        R1 = 9,
        R2 = 10
    };

    static int normalizeSlot(int slot);
    Jacobian observationJacobian(int slot) const;
    // 对两个半径进行边界限制。
    void limitRadius(State& state) const;
    Parameters params_;
    State x_;
    Covariance P_;
    Eigen::Matrix4d R_;
    bool initialized_ = false;
};