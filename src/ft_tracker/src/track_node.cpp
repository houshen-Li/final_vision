#include"ft_tracker/track_node.hpp"

TrackNode::TrackNode(): nh(), nnh("~"), it_(nh){
    image_pub = it_.advertise("/ft/debug/prediction_image", 1);
    camera_info_sub_ = nh.subscribe("/hk_camera/camera_info", 1,&TrackNode::CameraInfoCallback, this);
    marker_sub_ = nh.subscribe("/ft/debug/marker", 1,&TrackNode::MarkerCallback, this);
    image_sub = it_.subscribe("/hk_camera/image_raw", 1,&TrackNode::ImageCallback, this,image_transport::TransportHints("compressed", ros::TransportHints(), nnh));
}

void TrackNode::CameraInfoCallback(const sensor_msgs::CameraInfo::ConstPtr& msg){
    camera_info_ = msg;
}

void TrackNode::MarkerCallback(const visualization_msgs::Marker::ConstPtr& msg){
    // 只处理 tracker 发布的预测球
    if (msg->ns != "position_predict" || msg->id != 0)
        return;
    if (msg->action == visualization_msgs::Marker::DELETE) {
        marker_.reset();
    } 
    else if (msg->action == visualization_msgs::Marker::ADD) {
        marker_ = msg;
    }
}

void TrackNode::ImageCallback(const sensor_msgs::Image::ConstPtr& msg){
    try {
        auto view = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
        cv::Mat& image = view->image;

        if (marker_ && camera_info_) {
            const auto& p = marker_->pose.position;
            // 这里要求预测点已经在相机光学坐标系中
            const bool same_frame =marker_->header.frame_id == camera_info_->header.frame_id;
            const bool valid_point =std::isfinite(p.x) && std::isfinite(p.y) &&std::isfinite(p.z) && p.z > 0.0;

            if (same_frame && valid_point) {
                cv::Matx33d K;
                for (int i = 0; i < 9; ++i){
                    K(i / 3, i % 3) = camera_info_->K[i];
                }
                const cv::Mat D(camera_info_->D, true);
                const cv::Vec3d zero(0.0, 0.0, 0.0);
                const std::vector<cv::Point3d> points{cv::Point3d(p.x, p.y, p.z)};
                std::vector<cv::Point2d> pixels;
                cv::projectPoints(points, zero, zero, K, D, pixels);

                const auto& pixel = pixels.front();
                if (pixel.x >= 0 && pixel.x < image.cols &&pixel.y >= 0 && pixel.y < image.rows) {
                    cv::circle(image,cv::Point(cvRound(pixel.x), cvRound(pixel.y)),6, cv::Scalar(0, 255, 255), cv::FILLED);
                }
            }
        }
        // 没有有效预测点时也继续发布图像
        image_pub.publish(view->toImageMsg());
    } 
    catch (const cv_bridge::Exception& e) {
        ROS_ERROR_THROTTLE(1.0, "Image conversion failed: %s", e.what());
    } 
    catch (const cv::Exception& e) {
        ROS_ERROR_THROTTLE(1.0, "Projection failed: %s", e.what());
    }
}

int main(int argc, char** argv){
    ros::init(argc, argv, "track_image_node");
    TrackNode node;
    ros::spin();
    return 0;
}