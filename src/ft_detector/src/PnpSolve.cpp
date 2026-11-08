#include "ft_detector/PnpSolve.hpp"

void PnpSolve::get_armor_param(double small_w_mm, double small_h_mm,double large_w_mm, double large_h_mm){
    small_w_ = small_w_mm / 1000.0;
    small_h_ = small_h_mm / 1000.0;
    large_w_ = large_w_mm / 1000.0;
    large_h_ = large_h_mm / 1000.0;
}

void PnpSolve::get_CameraInfo(const sensor_msgs::CameraInfo::ConstPtr&info){
    //相机内参
    K_ = cv::Mat(3, 3, CV_64F);

    for (int i = 0; i < 9; ++i){
        K_.at<double>(i / 3, i % 3) = info->K[i];
    }
    //畸变系数
    D_ = cv::Mat(info->D, true);
    camera_ready_ = true;
}

bool PnpSolve::calculate_pose(Armor& armor, cv::Mat& rvec, cv::Mat& tvec){
    if (!camera_ready_)
        return false;

    double w = armor.is_large ? large_w_ : small_w_;
    double h = armor.is_large ? large_h_ : small_h_;

    if (w <= 0 || h <= 0)
        return false;

    // 物体系：原点位于四个模型点的中心
    // X 向右，Y 向下，Z 按右手系确定
    // 顺序：左上、右上、右下、左下
    std::vector<cv::Point3f> object_points = {
        {static_cast<float>(-w / 2), static_cast<float>(-h / 2), 0},
        {static_cast<float>( w / 2), static_cast<float>(-h / 2), 0},
        {static_cast<float>( w / 2), static_cast<float>( h / 2), 0},
        {static_cast<float>(-w / 2), static_cast<float>( h / 2), 0}
    };

    // 与模型点严格对应：这里使用灯条端点
    std::vector<cv::Point2f> image_points = {
        armor.left_light.top,
        armor.right_light.top,
        armor.right_light.bottom,
        armor.left_light.bottom
    };

    // 1. IPPE 求初始位姿，后面保留它的平移结果
    cv::Mat initial_rvec;
    cv::Mat initial_tvec;

    const bool success = cv::solvePnP(object_points, image_points,K_, D_,initial_rvec, initial_tvec,false, cv::SOLVEPNP_IPPE);
    if(!success) return false;
    // 2. 固定装甲板倾角
    //
    // 你的物体系：X 右、Y 下、Z 按右手系确定
    // 相机水平且无侧倾，上沿朝外：使用正的 15° 绕 X 轴旋转
    const double tilt = 15.0 * CV_PI / 180.0;

    const double ct = std::cos(tilt);
    const double st = std::sin(tilt);
    //表示绕x轴旋转的矩阵
    const cv::Mat R_tilt = (cv::Mat_<double>(3, 3) <<
        1,  0,   0,
        0, ct, -st,
        0, st,  ct);

    // 3. 搜索左右转向角
    //
    // 在相机水平的假设下，竖直轴沿相机 Y 方向。
    // 此处 yaw 是我们定义的“绕相机 Y 轴的左右转向参数”，
    const double yaw_min_deg = -70.0;
    const double yaw_max_deg =  70.0;
    const double yaw_step_deg = 1.0;

    double best_error = std::numeric_limits<double>::infinity();
    cv::Mat best_rvec;

    for (double yaw_deg = yaw_min_deg;yaw_deg <= yaw_max_deg;yaw_deg += yaw_step_deg){
        const double yaw = yaw_deg * CV_PI / 180.0;

        const double cy = std::cos(yaw);
        const double sy = std::sin(yaw);
        //绕y轴旋转的矩阵
        const cv::Mat R_yaw = (cv::Mat_<double>(3, 3) <<
            cy, 0, sy,
            0, 1,  0,
            -sy, 0, cy);

        // 先施加固定倾角，再绕竖直轴转向
        const cv::Mat R = R_yaw * R_tilt;

        // 检查这个姿态下所有模型点是否都在相机前方
        //把当前点转到相机坐标系下
        bool in_front = true;

        for (const auto& p : object_points){
            const double z =
                R.at<double>(2, 0) * p.x +
                R.at<double>(2, 1) * p.y +
                R.at<double>(2, 2) * p.z +
                initial_tvec.at<double>(2);

            if (z <= 0){
                in_front = false;
                break;
            }
        }

        if (!in_front) continue;

        cv::Mat candidate_rvec;
        cv::Rodrigues(R, candidate_rvec);

        // 4. 把这个候选姿态投影回图像
        std::vector<cv::Point2f> projected;
        cv::projectPoints(object_points,candidate_rvec,initial_tvec,K_, D_,projected);

        // 同济当前实现采用四个点的二维距离之和
        double error = 0.0;

        for (size_t k = 0; k < image_points.size(); ++k){
            error += cv::norm(projected[k] - image_points[k]);
        }

        if (!std::isfinite(error))
            continue;

        // 5. 保存投影误差最小的候选
        if (error < best_error){
            best_error = error;
            best_rvec = candidate_rvec.clone();
        }
    }

    if (best_rvec.empty())
        return false;

    // 输出：受倾角约束的旋转 + IPPE 求得的平移
    rvec = best_rvec.clone();
    tvec = initial_tvec.clone();

    return true;
}

void PnpSolve::draw_axes(cv::Mat& img, const cv::Mat& rvec, const cv::Mat& tvec)
{
    if (!camera_ready_)
        return;

    // 坐标轴长度 3 cm，单位为米
    std::vector<cv::Point3f> axes = {
        {0, 0, 0},
        {0.05f, 0, 0},
        {0, 0.05f, 0},
        {0, 0, 0.05f}
    };

    std::vector<cv::Point2f> projected;
    cv::projectPoints(axes, rvec, tvec, K_, D_, projected);

    // BGR：X 红，Y 绿，Z 蓝
    cv::line(img, projected[0], projected[1],cv::Scalar(0, 0, 255), 2);
    cv::line(img, projected[0], projected[2],cv::Scalar(0, 255, 0), 2);
    cv::line(img, projected[0], projected[3],cv::Scalar(255, 0, 0), 2);
}
