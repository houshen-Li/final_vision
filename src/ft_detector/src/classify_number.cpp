#include"ft_detector/classify_number.hpp"
#include "ft_detector/Detector.hpp"
int WARP_HEIGHT;
int WARP_WIDTH;
float TOP_Y;
float BOTTOM_Y;
Classify::Classify(){
    const std::string model_path="/home/homework/final_vision_ws/src/ft_bringup/models/mlp.onnx";
    auto model = ie.read_model(model_path);
    compiled_model=ie.compile_model(model,"CPU");
    infer_request=compiled_model.create_infer_request();
}
bool Classify::classify_number(cv::Mat& img, Armor& armor){
    cv::Mat num_img = process_image(img, armor);
    cv::Mat gray,binary,resized;
    cv::cvtColor(num_img, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, resized,cv::Size(28, 20),0, 0, cv::INTER_LINEAR);
    cv::threshold(gray, binary,0, 255,cv::THRESH_BINARY | cv::THRESH_OTSU);
    
    cv::imshow("binary",binary);
    cv::waitKey(1);

    cv::Mat blob = cv::dnn::blobFromImage(binary,1.0 / 255.0,cv::Size(),cv::Scalar(),false,false,CV_32F);
    const int nhwc_shape[4]={1,20,28,1};
    cv::Mat nhwc=blob.reshape(1,4,nhwc_shape);
    //每次先初始化一遍
    label_idx=0;
    infer_(nhwc,label_idx);
    return label_idx != 0;
}

void Classify::infer_(cv::Mat& blob,int&idx)
{
    ov::Tensor input = infer_request.get_input_tensor();
    const size_t bytes = blob.total() * blob.elemSize();
    std::memcpy(input.data<float>(),blob.ptr<float>(),bytes);
    infer_request.infer();

    // 后续从输出张量读取分类结果
    auto output_tensor=infer_request.get_tensor("12");
    cv::Mat det_output(1,9,CV_32FC1,output_tensor.data<float>());
    cv::Point maxLoc;
    double maxVal=0.0;
    cv::minMaxLoc(det_output,NULL,&maxVal,NULL,&maxLoc);
    // Softmax：最大分数对应的 exp(max_logit - max_logit) 等于 1
    cv::Mat exp_scores;
    cv::exp(det_output - maxVal, exp_scores);
    const double confidence = 1.0 / cv::sum(exp_scores)[0];
    if(confidence>=0.35&& maxLoc.x != 8){
        idx=maxLoc.x+1;
        std::cout<<confidence<<std::endl;
    }
}
//透视变换，获取数字
cv::Mat Classify::process_image(const cv::Mat& img,const Armor& armor){
    // 透视变换后的画布尺寸
    WARP_HEIGHT = 28;
    WARP_WIDTH = armor.is_large ? 54 : 32;

    // 灯条在画布中的上下位置，保留上下额外区域
    TOP_Y = 7.0f;
    BOTTOM_Y = 19.0f;

    // 原图坐标，顺序：左上、右上、右下、左下
    const cv::Point2f src_points[4] = {
        armor.left_light.top,
        armor.right_light.top,
        armor.right_light.bottom,
        armor.left_light.bottom
    };

    // 变换后对应的坐标，顺序必须一致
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
    // 裁剪中央数字区域，宽20、高28
    const cv::Rect roi((WARP_WIDTH - 20) / 2,0,20,28);
    cv::Mat number_image = warped(roi);
    return number_image;
}