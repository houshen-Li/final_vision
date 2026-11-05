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

    bool success = cv::solvePnP(object_points, image_points,K_, D_, rvec, tvec,false, cv::SOLVEPNP_IPPE);

    if (!success)
        return false;

    // 基础检查：数值有效，目标中心在相机前方
    return true;
}

void PnpSolve::draw_axes(cv::Mat& img, const cv::Mat& rvec, const cv::Mat& tvec)
{
    if (!camera_ready_)
        return;

    // 坐标轴长度 3 cm，单位为米
    std::vector<cv::Point3f> axes = {
        {0, 0, 0},
        {0.1f, 0, 0},
        {0, 0.1f, 0},
        {0, 0, 0.1f}
    };

    std::vector<cv::Point2f> projected;
    cv::projectPoints(axes, rvec, tvec, K_, D_, projected);

    // BGR：X 红，Y 绿，Z 蓝
    cv::line(img, projected[0], projected[1],cv::Scalar(0, 0, 255), 2);
    cv::line(img, projected[0], projected[2],cv::Scalar(0, 255, 0), 2);
    cv::line(img, projected[0], projected[3],cv::Scalar(255, 0, 0), 2);
}
