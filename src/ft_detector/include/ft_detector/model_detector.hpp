#pragma once
#include"ft_detector/Detector.hpp"
#include<openvino/openvino.hpp>
#include<opencv2/opencv.hpp>
#include"ft_bringup/ModelDetectorConfig.h"
#include<dynamic_reconfigure/server.h>
#include <chrono>
struct Armor_model{
    int color_index;
    int armor_index;
    std::vector<cv::Point2f> armor_pts=std::vector<cv::Point2f>(4);
};
class Detector_model{
public:
    Detector_model(const std::string model_path,const std::string color);
    void main_(cv::Mat&img);
    std::vector<Armor>actual_armors;
private:
    ov::Core ie;
    ov::CompiledModel compiled_model;
    ov::InferRequest infer_request;
    ov::Tensor input_tensor;
    std::string model_path_;
    std::string color_type;
    size_t num_channels;
    size_t input_w;
    size_t input_h;
    int left_,top_;
    double scale_;
    std::vector<Armor_model>armors;
    dynamic_reconfigure::Server<ft_bringup::ModelDetectorConfig>config_server_;
    cv::Mat process_img(cv::Mat&img);
    void infer_(cv::Mat&img);
    void draw(cv::Mat&img);
    void parse_datas();
    double total_processing_ms_ = 0.0;
    std::size_t processed_frames_ = 0;
};
