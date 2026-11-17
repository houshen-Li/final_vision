#include"ft_detector/Detector.hpp"
#include <algorithm>
#include <cmath>
#include<ros/ros.h>
//参数值
// HSV 阈值
cv::Scalar LOWER_RED_1;
cv::Scalar UPPER_RED_1;
cv::Scalar LOWER_RED_2;
cv::Scalar UPPER_RED_2;
cv::Scalar LOWER_YELLOW;
cv::Scalar UPPER_YELLOW;
cv::Scalar LOWER_BLUE;
cv::Scalar UPPER_BLUE;

// 形态学核
int KERNEL_WIDTH;
int KERNEL_HEIGHT;

// 灯条筛选
int MIN_CONTOUR_POINTS;
double MIN_AREA;
double MIN_LENGTH;
double MIN_ASPECT_RATIO;
double MAX_ASPECT_RATIO;
double MAX_TILT_DEG;

// 灯条配对
double MIN_LENGTH_RATIO;
double MAX_ANGLE_DIFF_DEG;
double MAX_Y_OFFSET_RATIO;

double SMALL_MIN_SPACING_RATIO;
double SMALL_MAX_SPACING_RATIO;
double LARGE_MIN_SPACING_RATIO;
double LARGE_MAX_SPACING_RATIO;

//构造函数读取yaml参数值
Detector::Detector():classify(){
    ros::NodeHandle nnh("~");
    //dynamic_reconfigure
    config_server_.setCallback([this](ft_bringup::DetectorConfig& config, uint32_t){
        // HSV：把三个整数重新组合成 cv::Scalar(H, S, V)
        LOWER_RED_1 = cv::Scalar(
            config.lower_red_1_h, config.lower_red_1_s, config.lower_red_1_v);
        UPPER_RED_1 = cv::Scalar(
            config.upper_red_1_h, config.upper_red_1_s, config.upper_red_1_v);

        LOWER_RED_2 = cv::Scalar(
            config.lower_red_2_h, config.lower_red_2_s, config.lower_red_2_v);
        UPPER_RED_2 = cv::Scalar(
            config.upper_red_2_h, config.upper_red_2_s, config.upper_red_2_v);

        LOWER_YELLOW = cv::Scalar(
            config.lower_yellow_h, config.lower_yellow_s, config.lower_yellow_v);
        UPPER_YELLOW = cv::Scalar(
            config.upper_yellow_h, config.upper_yellow_s, config.upper_yellow_v);

        LOWER_BLUE = cv::Scalar(
            config.lower_blue_h, config.lower_blue_s, config.lower_blue_v);
        UPPER_BLUE = cv::Scalar(
            config.upper_blue_h, config.upper_blue_s, config.upper_blue_v);

        // 灯条筛选
        MIN_AREA           = config.min_area;
        MIN_LENGTH         = config.min_length;
        MIN_ASPECT_RATIO   = config.min_aspect_ratio;
        MAX_ASPECT_RATIO   = config.max_aspect_ratio;

        // 灯条配对
        MIN_LENGTH_RATIO        = config.min_length_ratio;
        MAX_ANGLE_DIFF_DEG      = config.max_angle_diff_deg;
        MAX_Y_OFFSET_RATIO      = config.max_y_offset_ratio;
        SMALL_MIN_SPACING_RATIO = config.small_min_spacing_ratio;
        SMALL_MAX_SPACING_RATIO = config.small_max_spacing_ratio;
        LARGE_MIN_SPACING_RATIO = config.large_min_spacing_ratio;
        LARGE_MAX_SPACING_RATIO = config.large_max_spacing_ratio;

    });
    //从yaml中读取一些较固定的值
    // 形态学核
    nnh.param<int>("morphology/kernel_width", KERNEL_WIDTH, 3);
    nnh.param<int>("morphology/kernel_height", KERNEL_HEIGHT, 7);

    // 灯条筛选
    nnh.param<int>("light/min_contour_points", MIN_CONTOUR_POINTS, 3);
    nnh.param<double>("light/max_tilt_deg", MAX_TILT_DEG, 30.0);

}
//图像预处理
cv::Mat Detector::process_img(const cv::Mat&img,TargetColor color){
    //转hsv
    cv::Mat binary;
    if(color==TargetColor::RED){
        cv::Mat hsv,mask1,mask2,mask3;
        cv::cvtColor(img,hsv,cv::COLOR_BGR2HSV);
        cv::inRange(hsv,LOWER_RED_1,UPPER_RED_1,mask1);
        cv::inRange(hsv,LOWER_RED_2,UPPER_RED_2,mask2);
        cv::inRange(hsv,LOWER_YELLOW,UPPER_YELLOW,mask3);
        cv::bitwise_or(mask1, mask2, binary);
        cv::bitwise_or(binary, mask3, binary);
    }
    else{
        cv::Mat hsv;
        cv::cvtColor(img,hsv,cv::COLOR_BGR2HSV);
        cv::inRange(hsv,LOWER_BLUE,UPPER_BLUE,binary);
    }
    //形态学操作
    cv::Mat kernel=cv::getStructuringElement(cv::MORPH_RECT,cv::Size(KERNEL_WIDTH,KERNEL_HEIGHT));
    cv::morphologyEx(binary,binary,cv::MORPH_DILATE,kernel);
    return binary;
}

// 判断轮廓是否为候选灯条a
bool Detector::is_light(const std::vector<cv::Point>& contour)
{
    if (contour.size() < MIN_CONTOUR_POINTS)
        return false;

    // 排除面积过小的噪点
    if (cv::contourArea(contour) < MIN_AREA)
        return false;

    const cv::RotatedRect rect = cv::minAreaRect(contour);

    const float length =
        std::max(rect.size.width, rect.size.height);

    const float width =
        std::min(rect.size.width, rect.size.height);

    // 排除退化轮廓和过短灯条
    if (width <= 0.0f || length < MIN_LENGTH)
        return false;

    // 长宽比
    const float ratio = length / width;

    if (ratio < MIN_ASPECT_RATIO || ratio > MAX_ASPECT_RATIO)
        return false;

    cv::Point2f points[4];
    rect.points(points);

    const cv::Point2f edge1 = points[1] - points[0];
    const cv::Point2f edge2 = points[2] - points[1];

    // 取长边方向
    const cv::Point2f direction =
        cv::norm(edge1) >= cv::norm(edge2) ? edge1 : edge2;

    // 长边偏离竖直方向的角度：[0, 90] 度
    const double tilt =std::atan2(std::abs(direction.x),std::abs(direction.y)) * 180.0 / CV_PI;
    //std::cout<<tilt<<std::endl;

    return tilt <=MAX_TILT_DEG;
}
//储存light的信息
LightInfo Detector::make_light(const cv::RotatedRect& rect){

    cv::Point2f points[4];
    rect.points(points);

    cv::Point2f edge1 = points[1] - points[0];
    cv::Point2f edge2 = points[2] - points[1];

    cv::Point2f direction =
        cv::norm(edge1) >= cv::norm(edge2) ? edge1 : edge2;

    // 统一长边方向：朝图像下方
    if (direction.y < 0)
        direction = -direction;
    LightInfo light;
    light.center = rect.center;
    light.length = static_cast<float>(cv::norm(direction));
    light.top = rect.center - direction * 0.5f;
    light.bottom = rect.center + direction * 0.5f;

    // 相对竖直方向的角度
    light.angle =std::atan2(direction.x, direction.y) * 180.0 / CV_PI;

    return light;
}
//找灯条，并将灯条按横坐标排序
std::vector<std::vector<cv::Point>>Detector::detect_light(cv::Mat&img){
    //找轮廓
    std::vector<std::vector<cv::Point>>contours;
    std::vector<cv::Vec4i>hierarchy;
    cv::findContours(img,contours,hierarchy,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
    std::vector<std::vector<cv::Point>>lights;
    for(auto&c:contours){
        //std::cout<<contours.size()<<std::endl;
        if(is_light(c)){
            lights.push_back(c);
        }
    }
    // 按中心横坐标从左到右排序
    std::sort(lights.begin(), lights.end(),[](const std::vector<cv::Point>& a,const std::vector<cv::Point>& b)
    {
        return cv::minAreaRect(a).center.x< cv::minAreaRect(b).center.x;
    });
    return lights;
}
//配对灯条
bool Detector::is_pair(const LightInfo& left,const LightInfo& right,bool& is_large){
    // 1. 两根灯条长度应接近
    float length_ratio =
        std::min(left.length, right.length) /
        std::max(left.length, right.length);

    if (length_ratio <MIN_LENGTH_RATIO)
        return false;

    // 2. 两根灯条方向应接近
    float angle_diff = std::abs(left.angle - right.angle);
    angle_diff = std::min(angle_diff, 180.0f - angle_diff);

    if (angle_diff > MAX_ANGLE_DIFF_DEG)
        return false;

    float mean_length = (left.length + right.length) / 2.0f;
    float dx = right.center.x - left.center.x;
    float dy = right.center.y - left.center.y;

    if (dx <= 0)
        return false;

    // 3. 上下错位不能太大
    if (std::abs(dy) / mean_length > MAX_Y_OFFSET_RATIO)
        return false;

    // 4. 排除小干扰
    if(mean_length*dx<1000)
        return false;
    
    // 5. 间距相对于灯条长度的比例
    float spacing_ratio = dx / mean_length;

    if (spacing_ratio >= SMALL_MIN_SPACING_RATIO && spacing_ratio <= SMALL_MAX_SPACING_RATIO){
        is_large = false;
        return true;
    }

    if (spacing_ratio >= LARGE_MIN_SPACING_RATIO && spacing_ratio <= LARGE_MAX_SPACING_RATIO){
        is_large = true;
        return true;
    }

    return false;
}
void Detector::detect_armor(cv::Mat&img,TargetColor color){
    cv::Mat binary=process_img(img,color);

    std::vector<std::vector<cv::Point>>lights=detect_light(binary);
    std::vector<LightInfo>infos;
    for(auto&l:lights){
        cv::RotatedRect rrct=cv::minAreaRect(l);
        infos.push_back(make_light(rrct));
    }
    struct Candidate{
        size_t left;
        size_t right;
        bool is_large;
    };

    std::vector<Candidate> candidates;
    std::vector<int> match_count(infos.size(), 0);

    // 第一遍：收集通过几何的候选，统计每根灯条用了几次
    for (size_t i = 0; i < infos.size(); ++i)
    {
        for (size_t j = i + 1; j < infos.size(); ++j)
        {
            bool is_large = false;

            if (!is_pair(infos[i], infos[j], is_large))
                continue;

            candidates.push_back({i, j, is_large});
            ++match_count[i];
            ++match_count[j];
        }
    }

    // 第二遍：只有左右两根灯条都恰好使用一次，才保存为装甲板
    for (const auto& candidate : candidates)
    {
        if (match_count[candidate.left] > 1 ||
            match_count[candidate.right] > 1)
            continue;

        Armor a;
        a.left_light  = infos[candidate.left];
        a.right_light = infos[candidate.right];
        a.is_large    = candidate.is_large;
        a.color       = color;
        
        if(!classify.classify_number(img,a))continue;
        armors_.push_back(a);
    }
    //第三遍：识别装甲板上的数字
}
void Detector::main_(cv::Mat&img,const std::string color_type){
    //清空每帧的装甲板结果
    this->armors_.clear();
    //选择识别的灯条颜色
    if(color_type=="both"){  
        for(TargetColor color :{TargetColor::RED, TargetColor::BLUE}){

            detect_armor(img,color);
        }
    }
    else if(color_type=="blue"){
        detect_armor(img,TargetColor::BLUE);
    }
    else{
        detect_armor(img,TargetColor::RED);
    }
    for(auto&a:armors_){
        cv::line(img,a.left_light.top,a.right_light.top,cv::Scalar(0,255,0),2);
        cv::line(img,a.left_light.bottom,a.right_light.bottom,cv::Scalar(0,255,0),2);
    }
}
