#include"ft_detector/classify_number.hpp"
#include "ft_detector/Detector.hpp"
int WARP_HEIGHT;
int WARP_WIDTH;
float TOP_Y;
float BOTTOM_Y;
Classify::Classify(const std::string model_path){
    net_=cv::dnn::readNetFromONNX(model_path);
}
bool Classify::classify_number(cv::Mat& img, Armor& armor){
    cv::Mat num_img = process_image(img, armor);
    cv::Mat gray,binary,resized;
    cv::cvtColor(num_img, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, resized,cv::Size(20, 28),0, 0, cv::INTER_LINEAR);
    cv::threshold(resized, binary,0, 255,cv::THRESH_BINARY | cv::THRESH_OTSU);
    //每次先初始化一遍
    label_idx=0;
    infer_(binary,label_idx);
    //8为任何都检测不到，负样本
    if(label_idx==8)return false;

    //判断装甲板大小,1为大，其余为小
    if(label_idx==0){
        armor.is_large=true;
    }
    else armor.is_large=false;
    return true;
}
void Classify::infer_(cv::Mat& image,int&idx){
    cv::Mat blob=image.clone();
    blob/255.0;
    cv::dnn::blobFromImage(blob,blob);
    net_.setInput(blob);
    cv::Mat outputs=net_.forward();
    //do softmax
    float max_prob=*std::max_element(outputs.begin<float>(),outputs.end<float>());
    cv::Mat softmax_prob;
    cv::exp(outputs-max_prob,softmax_prob);
    float sum=static_cast<float>(cv::sum(softmax_prob)[0]);
    softmax_prob/=sum;
    double confidence;
    cv::Point class_id_point;
    cv::minMaxLoc(softmax_prob.reshape(1,1),nullptr,&confidence,nullptr,&class_id_point);
    idx=class_id_point.x;
}
//透视变换，获取数字
cv::Mat Classify::process_image(const cv::Mat& img,const Armor& armor){
    // 透视变换后的画布尺寸
    //长为中心距，宽为两个灯条长度的和（先粗略计算）
    WARP_WIDTH = armor.right_light.center.x-armor.left_light.center.x;
    WARP_HEIGHT=((armor.left_light.bottom.y-armor.left_light.top.y)+(armor.right_light.bottom.y-armor.right_light.top.y))*0.7;
    // 灯条在画布中的上下位置，保留上下额外区域
    TOP_Y = WARP_HEIGHT/4.0f;
    BOTTOM_Y =WARP_HEIGHT-TOP_Y;
    // 原图坐标，顺序：左上、右上、右下、左下
    const cv::Point2f src_points[4] = {
        armor.left_light.top,
        armor.right_light.top,
        armor.right_light.bottom,
        armor.left_light.bottom
    };

    // 变换后对应的坐标
    const cv::Point2f dst_points[4] = {
        {0.0f, TOP_Y},
        {static_cast<float>(WARP_WIDTH - 1), TOP_Y},
        {static_cast<float>(WARP_WIDTH - 1), BOTTOM_Y},
        {0.0f, BOTTOM_Y}
    };
    // 计算透视变换矩阵
    cv::Mat matrix = cv::getPerspectiveTransform(src_points, dst_points);
    // 将装甲板拉正
    cv::Mat warped;
    cv::warpPerspective(img,warped,matrix,cv::Size(WARP_WIDTH, WARP_HEIGHT));
    // 裁剪中央数字区域
    cv::Rect roi;
    roi.x=static_cast<int>(WARP_WIDTH/6.0f);
    roi.y=0;
    roi.width=static_cast<int>(WARP_WIDTH/3.0f*2.0);
    roi.height=WARP_HEIGHT;
    cv::Mat number_image = warped(roi);
    return number_image;
}