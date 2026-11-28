#pragma once
#include <ros/ros.h>
#include <opencv2/video/tracking.hpp>
#include <ft_detection/DetectionFrame.h>
#include <ft_detection/track.h>
#include <geometry_msgs/PoseArray.h>
#include <geometry_msgs/Quaternion.h>
#include <visualization_msgs/Marker.h>
#include <cstdint>
#include <string>
#include <dynamic_reconfigure/server.h>
#include <ft_bringup/TrackerConfig.h>
class Tracker{
public:
    Tracker(const ros::NodeHandle& nh,const ros::NodeHandle& private_nh);
private:
    void sub_tfCallback(const ft_detection::DetectionFrame::ConstPtr& msg);
    void init_filter(const ft_detection::Detection& detection,const ros::Time& stamp);
    void predict_filter(float dt);
    void publish_result(const std_msgs::Header& header,bool matched);
    void clear_visualization(const std_msgs::Header& header);
    ros::NodeHandle nh;
    ros::NodeHandle nnh;
    dynamic_reconfigure::Server<ft_bringup::TrackerConfig> config_server_;
    ros::Subscriber sub_;
    ros::Publisher pub_;
    ros::Publisher marker_pub_;
    cv::KalmanFilter kf_;
    // 是否还有一条有效轨迹，与消息里的 tracking 含义不同
    bool has_track_ = false;
    bool time_ready_ = false;
    bool target_is_red_ = false;
    bool target_is_large_ = false;
    uint32_t track_id_ = 0;
    uint32_t next_id_ = 1;
    ros::Time last_stamp_;
    ros::Time last_match_stamp_;
    std::string frame_id_;
    // 只用于显示，不进行旋转滤波
    geometry_msgs::Quaternion orientation_;
    double max_match_distance_;
    double lost_timeout_;
    double acceleration_std_x;
    double acceleration_std_y;
    double acceleration_std_z;
    double flight_time_;
    //xyz
    double measurement_std_x_;
    double measurement_std_y_;
    double measurement_std_z_;
};