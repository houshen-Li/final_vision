#pragma once
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>

// 只声明 Armor 是一个结构体
struct Armor;

class Classify {
private:
    void infer_(cv::Mat& img,int&idx);
    cv::Mat process_image(const cv::Mat& img,const Armor& armor);
    ov::Core ie;
    ov::CompiledModel compiled_model;
    ov::InferRequest infer_request;

public:
    Classify();
    bool classify_number(cv::Mat& img, Armor& armor);
    int label_idx;
};