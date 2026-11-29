#pragma once
#include<ros/ros.h>
#include<sensor_msgs/CameraInfo.h>
#include<sensor_msgs/Image.h>
#include<sensor_msgs/image_encodings.h>
#include<image_transport/image_transport.h>
#include<cv_bridge/cv_bridge.h>
#include<opencv2/core.hpp>
#include"ft_detector/Detector.hpp"
#include"ft_detector/PnpSolve.hpp"
#include<tf2/LinearMath/Matrix3x3.h>
#include<tf2/LinearMath/Quaternion.h>
#include<tf2_ros/transform_broadcaster.h>
#include<ft_detection/DetectionFrame.h>
#include<ft_detector/model_detector.hpp>
#include <memory>
#include <chrono>
class Input_img{
public:
    Input_img(const ros::NodeHandle& nh,const ros::NodeHandle& private_nh);
private:
    //订阅"/hk_camera/camera_info"，读取相机的参数
    void CameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr&msg);
    void ImageCallback(const sensor_msgs::Image::ConstPtr&msg);
    void collect_ft_detection_msg(const geometry_msgs::TransformStamped&tf_msg,ft_detection::Detection&Detection_msg,Armor&armor,int id);
    //发布tf坐标
    geometry_msgs::TransformStamped pubish_armor_tf(const cv::Mat&rvec,const cv::Mat&tvec,const ros::Time&stamp,const std::string&camera_frame,int id);
    ros::NodeHandle nh;
    ros::NodeHandle nnh;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    image_transport::Publisher image_pub_;
    ros::Subscriber camera_info_sub_;
    sensor_msgs::CameraInfoConstPtr camera_info_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    std::unique_ptr<Detector> detector_;
    std::string color_type;
    PnpSolve pnpsolve_;
    ros::Publisher armor_msg_pub;
    bool model;
    std::unique_ptr<Detector_model> model_detector_;
    double total_processing_ms_ = 0.0;
    std::size_t processed_frames_ = 0;
    std::vector<double> frame_times_ms_;
};
