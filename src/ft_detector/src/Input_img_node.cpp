#include<ros/ros.h>
#include<sensor_msgs/CameraInfo.h>
#include<sensor_msgs/Image.h>
#include<sensor_msgs/image_encodings.h>
#include<image_transport/image_transport.h>
#include<cv_bridge/cv_bridge.h>
#include<opencv2/core.hpp>
#include"ft_detector/Detector.hpp"
class Input_img{
public:
    Input_img():nh(),nnh("~"),it_(nh),detecotr_(){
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
    }
private:
    //订阅"/hk_camera/camera_info"，读取相机的参数
    void CameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr&msg){
        camera_info_=msg;
        ROS_INFO_THROTTLE(
            2.0,
            "CameraInfo: size=%ux%u, fx=%.2f, fy=%.2f, "
            "cx=%.2f, cy=%.2f, D count=%zu",
            msg->width, msg->height,
            msg->K[0], msg->K[4],
            msg->K[2], msg->K[5],
            msg->D.size());
    }

    void ImageCallback(const sensor_msgs::Image::ConstPtr&msg){
        try{
            //将解压缩后的照片转换成BGR格式
            const cv_bridge::CvImageConstPtr cv_image=cv_bridge::toCvShare(msg,sensor_msgs::image_encodings::BGR8);
            const cv::Mat&image=cv_image->image;

            //保留header.stamp 和 header.frame_id
            const std_msgs::Header&header=cv_image->header;

            //检测装甲板
            cv::Mat src=image.clone();
            detecotr_.main_(src,color_type);
            image_pub_.publish(cv_bridge::CvImage(msg->header,sensor_msgs::image_encodings::BGR8,src).toImageMsg());
    }
        catch(const cv_bridge::Exception& e){
            ROS_ERROR("cv_bridge error: %s", e.what());
        }

    }   
    ros::NodeHandle nh;
    ros::NodeHandle nnh;
    image_transport::ImageTransport it_;
    image_transport::Subscriber image_sub_;
    image_transport::Publisher image_pub_;
    ros::Subscriber camera_info_sub_;
    sensor_msgs::CameraInfoConstPtr camera_info_;
    Detector detecotr_;
    std::string color_type;

    
};

int main(int argc,char**argv){
    ros::init(argc,argv,"Input_img");
    Input_img d;
    ros::spin();
    return 0;
}

