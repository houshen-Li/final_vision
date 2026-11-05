#pragma once
#include <opencv2/opencv.hpp>
#include <sensor_msgs/CameraInfo.h>
#include "ft_detector/Detector.hpp"

class PnpSolve
{
public:
    // 输入毫米，内部换算为米
    void get_armor_param(double small_w_mm, double small_h_mm,double large_w_mm, double large_h_mm);

    void get_CameraInfo(const sensor_msgs::CameraInfo::ConstPtr& info);

    bool calculate_pose(Armor& armor, cv::Mat& rvec, cv::Mat& tvec);

    void draw_axes(cv::Mat& img, const cv::Mat& rvec, const cv::Mat& tvec);

private:
    cv::Mat K_;
    cv::Mat D_;
    bool camera_ready_ = false;

    double small_w_;
    double small_h_;
    double large_w_;
    double large_h_;
};