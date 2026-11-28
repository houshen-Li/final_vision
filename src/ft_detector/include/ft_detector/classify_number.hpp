#pragma once
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
struct Armor;
class Classify {
private:
    void infer_(cv::Mat& img,int&idx);
    cv::Mat process_image(const cv::Mat& img,const Armor& armor);
    cv::dnn::Net net_;
    std::string model_path_;
public:
    Classify(const std::string model_path);
    bool classify_number(cv::Mat& img, Armor& armor);
    int label_idx;
};