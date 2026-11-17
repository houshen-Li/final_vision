#include"ft_detector/model_detector.hpp"
double COLOR_SCORE;
double ARMOR_SCORE;
double SCOR_THRESHOD;
double NMS_THRESHOD;

double SMALL_MIN_RATIO;
double SMALL_MAX_RATIO;
Detector_model::Detector_model(const std::string model_path,const std::string color):model_path_(model_path),color_type(color){
    compiled_model=ie.compile_model(model_path,"CPU");
    infer_request=compiled_model.create_infer_request();
    //请求网络输入
    input_tensor=infer_request.get_tensor("images");
    ov::Shape tensor_shape=input_tensor.get_shape();
    num_channels=tensor_shape[1];
    input_h=tensor_shape[2];
    input_w=tensor_shape[3];
    //动态调参
    config_server_.setCallback([this](const ft_bringup::ModelDetectorConfig&config,uint32_t){
        COLOR_SCORE=config.color_score;
        ARMOR_SCORE=config.armor_score;
        SCOR_THRESHOD=config.score_threshod;
        NMS_THRESHOD=config.nms_threshod;
        SMALL_MIN_RATIO=config.small_min_spacing_ratio;
        SMALL_MAX_RATIO=config.small_max_spacing_ratio;
    });
}

cv::Mat Detector_model::process_img(cv::Mat&img){
    //图像预处理
    //等比例缩放，保证宽高都不超过画布
    const double scale=std::min(static_cast<double>(input_h)/img.rows,static_cast<double>(input_w)/img.cols);
    this->scale_=scale;
    const int new_width=static_cast<int>(std::round(img.cols*scale));
    const int new_height=static_cast<int>(std::round(img.rows*scale));
    cv::Mat resized_img;
    cv::resize(img,resized_img,cv::Size(new_width,new_height),0,0,cv::INTER_LINEAR);
    //计算四周补边
    const int left = (input_w - new_width) / 2;
    const int right = input_w - new_width - left;
    const int top = (input_h - new_height) / 2;
    const int bottom = input_h - new_height - top;
    this->left_=left;
    this->top_=top;
    cv::Mat padded;
    cv::copyMakeBorder(resized_img, padded,top, bottom, left, right,cv::BORDER_CONSTANT,cv::Scalar(124, 124, 124));
    cv::Mat rgb;
    cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);
    cv::Mat result;
    rgb.convertTo(result, CV_32F, 1.0 / 255.0);
    return result;
}
void Detector_model::infer_(cv::Mat&img){
    armors.clear();
    //转成NCHW
    cv::Mat blob = cv::dnn::blobFromImage(img);
    std::memcpy(input_tensor.data<float>(),blob.ptr<float>(),blob.total() * blob.elemSize());

    infer_request.infer();
    //解析结果
    const auto output_tensor=infer_request.get_tensor("output0");
    int out_rows=output_tensor.get_shape()[1];
    int out_cols=output_tensor.get_shape()[2];
    cv::Mat raw_output(out_rows,out_cols,CV_32F,(float*)output_tensor.data());
    //从 21*6300 转成 6300*21
    cv::Mat det_output;
    cv::transpose(raw_output, det_output);
    std::vector<cv::Rect>boxes;
    std::vector<float>confidences;
    std::vector<Armor_model>temp_armors;
    for(int row=0;row<det_output.rows;row++){
        const float *data=det_output.ptr<float>(row);
        //颜色
        float color_score=0.0;
        int color_idx=0;
        for(int col=0;col<4;col++){
            if(data[col]>color_score){
                color_score=data[col];
                color_idx=col;
            }
        }
        float armor_score=0.0;
        int armor_idx=0;
        for(int col=4;col<13;col++){
            if(data[col]>armor_score){
                armor_score=data[col];
                armor_idx=col-4;
            }
        }
    
        if(color_score<COLOR_SCORE||armor_score<ARMOR_SCORE)continue;
        double x1=static_cast<double>(data[13]-left_)/scale_;
        double y1=static_cast<double>(data[14]-top_)/scale_;
        double x2=static_cast<double>(data[15]-left_)/scale_;
        double y2=static_cast<double>(data[16]-top_)/scale_;
        double x3=static_cast<double>(data[17]-left_)/scale_;
        double y3=static_cast<double>(data[18]-top_)/scale_;
        double x4=static_cast<double>(data[19]-left_)/scale_;
        double y4=static_cast<double>(data[20]-top_)/scale_;

        std::vector<cv::Point2f>polygon={cv::Point2f(x1,y1),cv::Point2f(x2,y2),cv::Point2f(x3,y3),cv::Point2f(x4,y4)};
        cv::Rect box=cv::boundingRect(polygon);
        boxes.push_back(box);
        
        Armor_model armor;
        armor.color_index=color_idx;
        armor.armor_index=armor_idx;
        armor.armor_pts[0]=cv::Point2f(x1,y1);
        armor.armor_pts[1]=cv::Point2f(x4,y4);
        armor.armor_pts[2]=cv::Point2f(x3,y3);
        armor.armor_pts[3]=cv::Point2f(x2,y2);
        temp_armors.push_back(armor);
        confidences.push_back(armor_score*color_score);
    }
    //NMS去重
    std::vector<int>indices;
    cv::dnn::NMSBoxes(boxes,confidences,SCOR_THRESHOD,NMS_THRESHOD,indices);
    for(int i=0;i<indices.size();i++){
        int idx=indices[i];
        armors.push_back(temp_armors[idx]);
    }
}

void Detector_model::draw(cv::Mat&img){
    for(auto&a:actual_armors){
        cv::line(img,a.left_light.top,a.right_light.top,cv::Scalar(0,255,0),2);
        cv::line(img,a.left_light.bottom,a.right_light.bottom,cv::Scalar(0,255,0),2);
    }
    cv::imshow("show",img);
}
void Detector_model::parse_datas(){
    actual_armors.clear();
    int color_id;
    if(color_type=="blue")color_id=0;
    else color_id=1;
    for(int i=0;i<armors.size();i++){
        //0为蓝色，1为红色
        if(armors[i].color_index!=color_id){
            continue;
        }
        LightInfo left_info,right_info;
        left_info.top=armors[i].armor_pts[0];
        left_info.bottom=armors[i].armor_pts[3];
        right_info.top=armors[i].armor_pts[1];
        right_info.bottom=armors[i].armor_pts[2];
        Armor armor;
        armor.left_light=left_info;
        armor.right_light=right_info;
        //判断大小装甲板
        // 两侧长度
        left_info.length = cv::norm(left_info.bottom - left_info.top);
        right_info.length = cv::norm(right_info.bottom - right_info.top);

        // 两侧中心
        left_info.center =(left_info.top + left_info.bottom) * 0.5f;
        right_info.center =(right_info.top + right_info.bottom) * 0.5f;

        const float mean_length =(left_info.length + right_info.length) * 0.5f;
        const float dx =right_info.center.x - left_info.center.x;
        const float spacing_ratio = dx / mean_length;


        if (spacing_ratio >= SMALL_MIN_RATIO &&spacing_ratio <= SMALL_MAX_RATIO){
            armor.is_large = false;
        }
        else armor.is_large = true;
        armor.color = (armors[i].color_index == 0)? TargetColor::BLUE: TargetColor::RED;
        actual_armors.push_back(armor);
    }
}
void Detector_model::main_(cv::Mat&img){
    cv::Mat processed = process_img(img);
    infer_(processed);
    parse_datas();
    draw(img);
    
}
/*int main(){
    cv::Mat img=cv::imread("/home/homework/final_vision_ws/sample_2.jpg");
    Detector_model d("/home/vision_exam/nn_model/armor.onnx","red");
    d.main_(img);
    cv::waitKey(0);
}*/