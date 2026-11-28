#pragma once
#include<opencv2/opencv.hpp>
#include<iostream>
#include<ft_bringup/DetectorConfig.h>
#include<dynamic_reconfigure/server.h>
#include<ft_detector/classify_number.hpp>
enum class TargetColor{RED,BLUE};
struct LightInfo{
    cv::Point2f center;
    cv::Point2f top;
    cv::Point2f bottom;
    float length;
    float angle;
};
struct Armor{
    LightInfo left_light;
    LightInfo right_light;
    bool is_large;
    TargetColor color;
};
class Detector{
public:
    Detector(const std::string&model_path);
    void main_(cv::Mat&img,const std::string color_type);
    std::vector<Armor>armors_;
private:
    cv::Mat process_img(const cv::Mat&img,TargetColor color);
    bool is_light(const std::vector<cv::Point>&contour);
    std::vector<std::vector<cv::Point>>detect_light(cv::Mat&img);
    LightInfo make_light(const cv::RotatedRect& rect);
    bool is_pair(const LightInfo& left, const LightInfo& right,bool& is_large);
    void detect_armor(cv::Mat&img,TargetColor color);
    bool has_white_between(const cv::Mat& white_mask,const LightInfo& left,const LightInfo& right);
    dynamic_reconfigure::Server<ft_bringup::DetectorConfig>config_server_;
    std::unique_ptr<Classify> classify;
};


