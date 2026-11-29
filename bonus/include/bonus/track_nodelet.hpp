#include<ros/ros.h>
#include <visualization_msgs/Marker.h>
#include<opencv2/opencv.hpp>
#include<image_transport/image_transport.h>
#include<sensor_msgs/Image.h>
#include<cv_bridge/cv_bridge.h>
#include<sensor_msgs/image_encodings.h>
class TrackNode{
public:
    TrackNode(const ros::NodeHandle& nh,const ros::NodeHandle& private_nh);
private:
    ros::NodeHandle nh;
    ros::NodeHandle nnh;
    image_transport::Publisher image_pub;
    image_transport::Subscriber image_sub;
    image_transport::ImageTransport it_;
    ros::Subscriber marker_sub_;
    ros::Subscriber camera_info_sub_;
    visualization_msgs::Marker::ConstPtr marker_;
    sensor_msgs::CameraInfo::ConstPtr camera_info_;
    void MarkerCallback(const visualization_msgs::Marker::ConstPtr& msg);
    void CameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr& msg);  
    void ImageCallback(const sensor_msgs::Image::ConstPtr&msg);
};