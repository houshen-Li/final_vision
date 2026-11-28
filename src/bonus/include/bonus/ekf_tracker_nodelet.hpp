#pragma once
#include "ft_tracker/ekf.hpp"
#include <ros/ros.h>
#include <std_msgs/Header.h>
#include <geometry_msgs/Point.h>
#include <geometry_msgs/Pose.h>
#include <visualization_msgs/Marker.h>
#include <ft_detection/DetectionFrame.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/Image.h>
#include <image_transport/image_transport.h>
#include"ft_detection/TargetSelect.h"
#include <map>
class EkfTrackNode {
public:
    EkfTrackNode(const ros::NodeHandle& nh,const ros::NodeHandle& private_nh);
private:
    using Observation = RotatingArmorEkf::Observation;
    struct Prediction {
        std_msgs::Header header;
        geometry_msgs::Point point;    // 未来装甲板中心
        geometry_msgs::Point current;  // 当前滤波后的装甲板中心
        geometry_msgs::Point center;   // 当前车体中心
        bool visible = false;
        bool current_visible = false;
        bool center_visible = false;
        bool measured = false;
    };
    RotatingArmorEkf::Parameters readParameters();
    static Eigen::Vector3d toTracking(const Eigen::Vector3d& point);
    static geometry_msgs::Point toCamera(const Eigen::Vector3d& point);
    bool getObservation(const geometry_msgs::Pose& pose,Observation& observation) const;
    void detectionCallback(const ft_detection::DetectionFrame::ConstPtr& msg);
    void cameraCallback(const sensor_msgs::CameraInfo::ConstPtr& msg);
    void imageCallback(const sensor_msgs::Image::ConstPtr& msg);
    void publishMarker(const Prediction& prediction);
    void drawImage(const ros::Time& stamp);
    ros::NodeHandle nh_;
    ros::NodeHandle pnh_;
    image_transport::ImageTransport it_;
    RotatingArmorEkf ekf_;
    ros::Subscriber detection_sub_;
    ros::Subscriber camera_sub_;
    image_transport::Subscriber image_sub_;
    ros::Publisher marker_pub_;
    image_transport::Publisher image_pub_;
    ros::Timer timer_;
    sensor_msgs::CameraInfo::ConstPtr camera_info_;
    std_msgs::Header last_header_;
    ros::Time last_seen_;
    ros::Time last_receive_;
    ros::Time last_image_stamp_;
    std::map<ros::Time, sensor_msgs::Image::ConstPtr> images_;
    std::map<ros::Time, Prediction> predictions_;
    ros::Publisher target_pub_;
    uint32_t target_id_ = 0;
    uint32_t next_target_id_ = 1;
    double lead_time_;
    double lost_timeout_;
    double position_gate_;
    double yaw_gate_;
    bool tracking_ = false;
    bool tracked_red_ = false;
};