#include"ft_detector/Input_img_node.hpp"
Input_img::Input_img():nh(),nnh("~"),it_(nh),pnpsolve_(){
    std::string camera_info_topic;
    int queue_size;
    nnh.param<std::string>("camera_info_topic",camera_info_topic,"/hk_camera/camera_info");
    nnh.param<int>("queue_size",queue_size,1);
    camera_info_sub_=nh.subscribe(camera_info_topic,queue_size,&Input_img::CameraInfoCallback,this);
    std::string image_topic;
    nnh.param<std::string>("image_topic",image_topic,"/hk_camera/image_raw");
    image_sub_=it_.subscribe(image_topic,queue_size,&Input_img::ImageCallback,this,image_transport::TransportHints("compressed",ros::TransportHints(),nnh));
    image_pub_=it_.advertise("/ft/debug/image",queue_size);
    //检测的颜色
    nnh.param<std::string>("color_type",color_type,"red");
    //从参数服务器中读取装甲板大小
    double small_w_;
    double small_h_;
    double large_w_;
    double large_h_;
    nnh.param<double>("small_w_",small_w_,120);
    nnh.param<double>("small_h_",small_h_,125);
    nnh.param<double>("large_w_",large_w_,235);
    nnh.param<double>("large_h_",large_h_,127);
    pnpsolve_.get_armor_param(small_w_,small_h_,large_w_,large_h_);
    //装甲板信息发布
    armor_msg_pub=nh.advertise<ft_detection::DetectionFrame>("/ft/detection",2);
    //模型初始化
    nnh.param<bool>("use_model",model,true);
    if(model){
        std::string model_path;
        nnh.param<std::string>("model_path",model_path,"../../ft_bringup/models/armor.onnx");
        model_detector_ = std::make_unique<Detector_model>(model_path, color_type);
    }
    else{
        std::string model_path;
        nnh.param<std::string>("tradition_model_path",model_path,"../../ft_bringup/models/mlp.onnx");
        detector_=std::make_unique<Detector>(model_path);
    }
    
}
    //订阅"/hk_camera/camera_info"，读取相机的参数
void Input_img::CameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr&msg){
    camera_info_=msg;
    pnpsolve_.get_CameraInfo(this->camera_info_);
}
void Input_img::collect_ft_detection_msg(const geometry_msgs::TransformStamped&tf_msg,ft_detection::Detection&Detection_msg,Armor&armor,int id){
    Detection_msg.is_red = (armor.color == TargetColor::RED);
    Detection_msg.id=id;
    Detection_msg.is_large_armor=armor.is_large;
    Detection_msg.confidence=1.0;
    //平移
    Detection_msg.pose.position.x=tf_msg.transform.translation.x;
    Detection_msg.pose.position.y=tf_msg.transform.translation.y;
    Detection_msg.pose.position.z=tf_msg.transform.translation.z;
    //旋转
    Detection_msg.pose.orientation.x=tf_msg.transform.rotation.x;
    Detection_msg.pose.orientation.y=tf_msg.transform.rotation.y;
    Detection_msg.pose.orientation.z=tf_msg.transform.rotation.z;
    Detection_msg.pose.orientation.w=tf_msg.transform.rotation.w;

    const cv::Point2f points[4] = {
        armor.left_light.top,
        armor.right_light.top,
        armor.right_light.bottom,
        armor.left_light.bottom
    };

    for (int k = 0; k < 4; ++k){
        Detection_msg.corners[k].x = points[k].x;
        Detection_msg.corners[k].y = points[k].y;
        Detection_msg.corners[k].z = 0.0f;
    }
}
void Input_img::ImageCallback(const sensor_msgs::Image::ConstPtr&msg){
    try{
        const auto start = std::chrono::steady_clock::now();
        //将解压缩后的照片转换成BGR格式
        const cv_bridge::CvImageConstPtr cv_image=cv_bridge::toCvShare(msg,sensor_msgs::image_encodings::BGR8);
        const cv::Mat&image=cv_image->image;
        //保留header.stamp 和 header.frame_id
        const std_msgs::Header&header=cv_image->header;
        //检测装甲板
        cv::Mat src=image.clone();
        //判断是用模型检测还是传统检测
        std::vector<Armor> detected_armors;
        if (model){
            model_detector_->main_(src);
            detected_armors=model_detector_->actual_armors;
        }
        else{
            detector_->main_(src, color_type);
            detected_armors = detector_->armors_;
        }
        //解算pnp并发布信息
        cv::Mat rvec,tvec;
        ft_detection::DetectionFrame DetectionFrame_msg;
        if (camera_info_ && !camera_info_->header.frame_id.empty()){
            int id=0;
            DetectionFrame_msg.header=header;
            DetectionFrame_msg.header.frame_id=camera_info_->header.frame_id;
            for(auto&armor:detected_armors){
                id++;
                //检测到装甲板就发图片和信息
                if(pnpsolve_.calculate_pose(armor,rvec,tvec)){
                    ft_detection::Detection Detection_msg;
                    pnpsolve_.draw_axes(src,rvec,tvec);
                    geometry_msgs::TransformStamped tf_msg=pubish_armor_tf(rvec,tvec,header.stamp,camera_info_->header.frame_id,id);
                    collect_ft_detection_msg(tf_msg,Detection_msg,armor,id);
                    DetectionFrame_msg.detections.push_back(Detection_msg);
                }
            }
            //发布/ft/detection
            armor_msg_pub.publish(DetectionFrame_msg);
        }
        image_pub_.publish(cv_bridge::CvImage(msg->header,sensor_msgs::image_encodings::BGR8,src).toImageMsg());
        //计算单帧平均帧率
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms =std::chrono::duration<double, std::milli>(end - start).count();
        total_processing_ms_ += elapsed_ms;
        ++processed_frames_;
        frame_times_ms_.push_back(elapsed_ms);
        // 每处理 100 帧输出一次
        if (processed_frames_ % 100 == 0) {
            /*ROS_INFO(
                "Processing: frames=%zu, current=%.2f ms, average=%.2f ms",
                processed_frames_,
                elapsed_ms,
                total_processing_ms_ / processed_frames_);*/
        }
        // 每收集 500 帧，统计这一批的平均耗时和 P95
        if (frame_times_ms_.size() >= 500) {
            const double average =std::accumulate(frame_times_ms_.begin(),frame_times_ms_.end(), 0.0)/ frame_times_ms_.size();
            std::sort(frame_times_ms_.begin(), frame_times_ms_.end());
            const std::size_t index = static_cast<std::size_t>(std::ceil(0.95 * frame_times_ms_.size())) - 1;
            const double p95 = frame_times_ms_[index];
            //ROS_INFO("Frames=%zu, average=%.2f ms, P95=%.2f ms",frame_times_ms_.size(), average, p95);
            frame_times_ms_.clear();
        }
    }
    catch(const cv_bridge::Exception& e){
        ROS_ERROR("cv_bridge error: %s", e.what());
    }
} 
//发布tf坐标
geometry_msgs::TransformStamped Input_img::pubish_armor_tf(const cv::Mat&rvec,const cv::Mat&tvec,const ros::Time&stamp,const std::string&camera_frame,int id){
    //转成3*3旋转矩阵
    cv::Mat R;
    cv::Rodrigues(rvec,R);
    //OpenCV矩阵转tf2矩阵
    tf2::Matrix3x3 rotation(
        R.at<double>(0, 0), R.at<double>(0, 1), R.at<double>(0, 2),
        R.at<double>(1, 0), R.at<double>(1, 1), R.at<double>(1, 2),
        R.at<double>(2, 0), R.at<double>(2, 1), R.at<double>(2, 2)
    );
    //旋转矩阵转四元数
    tf2::Quaternion q;
    rotation.getRotation(q);
    q.normalize();
    geometry_msgs::TransformStamped tf_msg;
    tf_msg.header.stamp=stamp;
    tf_msg.header.frame_id=camera_frame;
    tf_msg.child_frame_id="armor_"+std::to_string(id);
    //平移
    tf_msg.transform.translation.x=tvec.at<double>(0);
    tf_msg.transform.translation.y = tvec.at<double>(1);
    tf_msg.transform.translation.z = tvec.at<double>(2);
    //旋转
    tf_msg.transform.rotation.x=q.x();
    tf_msg.transform.rotation.y = q.y();
    tf_msg.transform.rotation.z = q.z();
    tf_msg.transform.rotation.w = q.w();
    tf_broadcaster_.sendTransform(tf_msg);
    return tf_msg;
}  
int main(int argc,char**argv){
    ros::init(argc,argv,"Input_img");
    Input_img d;
    ros::spin();
    return 0;
}

