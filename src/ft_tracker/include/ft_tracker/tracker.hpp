#pragma once

#include <ros/ros.h>
#include <opencv2/video/tracking.hpp>
#include <ft_detection/DetectionFrame.h>
#include <geometry_msgs/PoseArray.h>
#include <string>
#include <vector>

class Tracker
{
public:
    Tracker();

private:
    // 一条轨迹：保存一个目标的信息
    struct Track
    {
        int id;
        bool is_red;
        bool is_large;

        // 每个目标都有自己的滤波器
        cv::KalmanFilter kf;

        // 最近一次成功匹配检测的时间
        ros::Time last_match_stamp;
    };

    void sub_tfCallback(
        const ft_detection::DetectionFrame::ConstPtr& msg);

    Track create_track(
        const ft_detection::Detection& detection,
        const ros::Time& stamp);

    void predict_track(Track& track, float dt);

    ros::NodeHandle nh;
    ros::NodeHandle nnh;

    ros::Subscriber sub_;
    ros::Publisher pub_;

    std::vector<Track> tracks_;

    int next_id_ = 0;

    bool time_ready_ = false;
    ros::Time last_stamp_;
    std::string frame_id_;

    double max_match_distance_;
    double lost_timeout_;
    double measurement_std_;
    double acceleration_std_;

    ros::Publisher poses_pub_;
};