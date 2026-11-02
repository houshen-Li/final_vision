#include"ft_detector/Detector.hpp"
#include <algorithm>
#include <cmath>
//图片显示偏黄色
cv::Scalar LOWER_1(0,100,100);
cv::Scalar UPPER_1(10,255,255);
cv::Scalar LOWER_2(170, 100, 100);
cv::Scalar UPPER_2(179, 255, 255);
cv::Scalar LOWER_YELLOW(20, 100, 100);
cv::Scalar UPPER_YELLOW(35, 255, 255);
//蓝色
cv::Scalar LOWER_BLUE(90, 100, 100);
cv::Scalar UPPER_BLUE(130, 255, 255);

//图像预处理
cv::Mat Detector::process_img(const cv::Mat&img,TargetColor color){
    //转hsv
    cv::Mat binary;
    if(color==TargetColor::RED){
        cv::Mat hsv,mask1,mask2,mask3;
        cv::cvtColor(img,hsv,cv::COLOR_BGR2HSV);
        cv::inRange(hsv,LOWER_1,UPPER_1,mask1);
        cv::inRange(hsv,LOWER_2,UPPER_2,mask2);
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
    cv::Mat kernel=cv::getStructuringElement(cv::MORPH_RECT,cv::Size(3,7));
    cv::morphologyEx(binary,binary,cv::MORPH_DILATE,kernel);
    return binary;
}

// 判断轮廓是否为候选灯条
bool Detector::is_light(const std::vector<cv::Point>& contour)
{
    if (contour.size() < 3)
        return false;

    // 排除面积过小的噪点
    if (cv::contourArea(contour) < 5.0)
        return false;

    const cv::RotatedRect rect = cv::minAreaRect(contour);

    const float length =
        std::max(rect.size.width, rect.size.height);

    const float width =
        std::min(rect.size.width, rect.size.height);

    // 排除退化轮廓和过短灯条
    if (width <= 0.0f || length < 6.0f)
        return false;

    // 长宽比
    const float ratio = length / width;

    if (ratio < 2.0f || ratio > 15.0f)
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

    return tilt <= 30.0;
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
    if (left.length <= 0 || right.length <= 0)
        return false;

    // 1. 两根灯条长度应接近
    float length_ratio =
        std::min(left.length, right.length) /
        std::max(left.length, right.length);

    if (length_ratio < 0.8f)
        return false;

    // 2. 两根灯条方向应接近
    float angle_diff = std::abs(left.angle - right.angle);
    angle_diff = std::min(angle_diff, 180.0f - angle_diff);

    if (angle_diff > 10.0f)
        return false;

    float mean_length = (left.length + right.length) / 2.0f;
    float dx = right.center.x - left.center.x;
    float dy = right.center.y - left.center.y;

    if (dx <= 0)
        return false;

    // 3. 上下错位不能太大
    if (std::abs(dy) / mean_length > 0.3f)
        return false;

    // 4. 间距相对于灯条长度的比例
    float spacing_ratio = dx / mean_length;

    if (spacing_ratio >= 1.5f && spacing_ratio <= 2.8f)
    {
        is_large = false;
        return true;
    }

    if (spacing_ratio >= 3.2f && spacing_ratio <= 4.5f)
    {
        is_large = true;
        return true;
    }

    return false;
}
void Detector::main_(cv::Mat&img){
    //清空每帧的装甲板结果
    this->armors_.clear();
    cv::Mat result=img.clone();  
    for(TargetColor color :{TargetColor::RED, TargetColor::BLUE}){
      
        cv::Mat binary=process_img(result,color);

        std::vector<std::vector<cv::Point>>lights=detect_light(binary);
        std::vector<LightInfo>infos;
        for(auto&l:lights){
            cv::RotatedRect rrct=cv::minAreaRect(l);
            infos.push_back(make_light(rrct));
        }
        for (size_t i = 0; i < infos.size(); ++i){
            for (size_t j = i + 1; j < infos.size(); ++j){
                bool is_large = false;

                if (!is_pair(infos[i], infos[j], is_large))
                    continue;

                // 通过几何筛选，得到一个候选装甲板
                //测试可去
                /*std::cout << "候选配对: " << i << " - " << j
                        << (is_large ? " large" : " small")
                        << '\n';
                cv::line(img,infos[i].top,infos[j].top,cv::Scalar(0,255,0),2);
                cv::line(img,infos[i].bottom,infos[j].bottom,cv::Scalar(0,255,0),2);*/
                
                Armor a;
                a.left_light=infos[i];
                a.right_light=infos[j];
                a.is_large=is_large;
                a.color=color;
                this->armors_.push_back(a);
                // 这里先保存候选，之后统一处理共用灯条的冲突
            }
        }
        for(auto&a:armors_){
            cv::line(img,a.left_light.top,a.right_light.top,cv::Scalar(0,255,0),2);
            cv::line(img,a.left_light.bottom,a.right_light.bottom,cv::Scalar(0,255,0),2);
        }
        //测试可去
        for(int i=0;i<lights.size();i++){
            cv::RotatedRect rrect=cv::minAreaRect(lights[i]);
            cv::Point2f points[4];
            rrect.points(points);
            for (int i = 0; i < 4; ++i)
            {
                cv::line(img, points[i], points[(i + 1) % 4],cv::Scalar(255, 0, 255), 1);
            }
        }
    }

}
//test
/*int main(){
    cv::Mat src=cv::imread("/home/homework/final_vision_ws/sample_2.jpg");
    Detector d(src);
    d.main_(src);
    cv::waitKey(0);
}*/