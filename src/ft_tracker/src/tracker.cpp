#include "ft_tracker/tracker.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
Tracker::Tracker(): nh(), nnh("~"), kf_(6, 3),config_server_(nnh){
    std::string sub_topic;
    std::string pub_topic;
    int queue_size;
    ROS_WARN("TRACKER_NEW_VERSION_001");
    nnh.param<int>("queue_size", queue_size, 1);
    nnh.param<std::string>("tracker_topic", sub_topic, "/ft/detection");
    nnh.param<std::string>("pub_topic", pub_topic, "/ft/track");
    nnh.param<double>("max_match_distance", max_match_distance_, 0.5);
    nnh.param<double>("lost_timeout", lost_timeout_, 0.5);
    nnh.param<double>("flight_time", flight_time_, 0.1);
    config_server_.setCallback([this](ft_bringup::TrackerConfig& config, uint32_t){
        max_match_distance_ = config.max_match_distance;
        lost_timeout_ = config.lost_timeout;
        acceleration_std_x = config.acceleration_std_x;
        acceleration_std_y = config.acceleration_std_y;
        acceleration_std_z = config.acceleration_std_z;
        flight_time_ = config.flight_time;
        //xyz
        measurement_std_x_ = config.measurement_std_x;
        measurement_std_y_ = config.measurement_std_y;
        measurement_std_z_ = config.measurement_std_z;
        // R 原本只在初始化轨迹时设置。
        // 这里同步更新，保证调整后当前轨迹也立即生效。
        auto& R = kf_.measurementNoiseCov;
        R.setTo(0);
        R.at<float>(0, 0) = measurement_std_x_ * measurement_std_x_;
        R.at<float>(1, 1) = measurement_std_y_ * measurement_std_y_;
        R.at<float>(2, 2) = measurement_std_z_ * measurement_std_z_;
    });
    pub_ = nh.advertise<ft_detection::track>(pub_topic, queue_size);
    marker_pub_ = nh.advertise<visualization_msgs::Marker>("/ft/debug/marker", queue_size);
    sub_ = nh.subscribe(sub_topic, queue_size,&Tracker::sub_tfCallback, this);
}
void Tracker::init_filter(const ft_detection::Detection& detection,const ros::Time& stamp){
    // 重新捕获时清除旧滤波状态
    kf_.init(6, 3);
    const auto& p = detection.pose.position;
    kf_.statePost = (cv::Mat_<float>(6, 1) <<
        p.x, p.y, p.z, 0, 0, 0);
    // H：观测 x、y、z
    kf_.measurementMatrix = (cv::Mat_<float>(3, 6) <<
        1, 0, 0, 0, 0, 0,
        0, 1, 0, 0, 0, 0,
        0, 0, 1, 0, 0, 0);
    // R：测量噪声协方差
    auto& R = kf_.measurementNoiseCov;
    R.setTo(0);
    R.at<float>(0, 0) = measurement_std_x_ * measurement_std_x_;
    R.at<float>(1, 1) = measurement_std_y_ * measurement_std_y_;
    R.at<float>(2, 2) = measurement_std_z_ * measurement_std_z_;
    // P：初始估计误差协方差
    kf_.errorCovPost = cv::Mat::zeros(6, 6, CV_32F);
    double measurement_std_=0.1;
    const float variance = static_cast<float>(measurement_std_ * measurement_std_);
    for (int i = 0; i < 3; ++i){
        kf_.errorCovPost.at<float>(i, i) = variance;
        kf_.errorCovPost.at<float>(i + 3, i + 3) = 1.0f;
    }
    target_is_red_ = detection.is_red;
    target_is_large_ = detection.is_large_armor;
    orientation_ = detection.pose.orientation;
    track_id_ = next_id_++;
    last_match_stamp_ = stamp;
    has_track_ = true;
}
void Tracker::predict_filter(float dt){
    // F：匀速运动模型
    kf_.transitionMatrix = cv::Mat::eye(6, 6, CV_32F);
    for (int i = 0; i < 3; ++i){
        kf_.transitionMatrix.at<float>(i, i + 3) = dt;
    }
    // Q：每个时间段内的随机加速度模型
    const float dt2 = dt * dt;
    const float dt3 = dt2 * dt;
    const float dt4 = dt2 * dt2;
    kf_.processNoiseCov = cv::Mat::zeros(6, 6, CV_32F);
    const float q_x = static_cast<float>(acceleration_std_x * acceleration_std_x);
    kf_.processNoiseCov.at<float>(0, 0) =q_x * dt4 / 4.0f;
    kf_.processNoiseCov.at<float>(0, 0 + 3) =q_x * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(0 + 3, 0) =q_x * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(0 + 3, 0 + 3) =q_x * dt2;
    const float q_y = static_cast<float>(acceleration_std_x * acceleration_std_x);
    kf_.processNoiseCov.at<float>(1, 1) =q_y * dt4 / 4.0f;
    kf_.processNoiseCov.at<float>(1, 1 + 3) =q_y * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(1 + 3, 1) =q_y * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(1 + 3, 1 + 3) =q_y * dt2;
    const float q_z = static_cast<float>(acceleration_std_z * acceleration_std_z);
    kf_.processNoiseCov.at<float>(2, 2) =q_z * dt4 / 4.0f;
    kf_.processNoiseCov.at<float>(2, 2 + 3) =q_z * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(2 + 3, 2) =q_z * dt3 / 2.0f;
    kf_.processNoiseCov.at<float>(2 + 3, 2 + 3) =q_z * dt2;
    kf_.predict();
}
void Tracker::sub_tfCallback(const ft_detection::DetectionFrame::ConstPtr& msg){
    if (msg->header.frame_id.empty())
        return;
    const ros::Time stamp = msg->header.stamp;
    // bag 循环导致时间倒退，或坐标系改变：重新开始
    if (time_ready_ &&(stamp < last_stamp_ ||msg->header.frame_id != frame_id_)){
        has_track_ = false;
        time_ready_ = false;
    }
    const float dt = time_ready_? static_cast<float>((stamp - last_stamp_).toSec()): 0.0f;
    last_stamp_ = stamp;
    frame_id_ = msg->header.frame_id;
    time_ready_ = true;
    // 超时后才允许重新选择目标
    if (has_track_ &&(stamp - last_match_stamp_).toSec() > lost_timeout_){
        has_track_ = false;
    }
    // 将旧状态预测到当前图像时刻
    if (has_track_){
        predict_filter(dt);
    }
    const ft_detection::Detection* selected = nullptr;
    double best_distance = std::numeric_limits<double>::infinity();
    for (const auto& detection : msg->detections){
        const auto& p = detection.pose.position;
        if (!std::isfinite(p.x) ||
            !std::isfinite(p.y) ||
            !std::isfinite(p.z) ||
            p.z <= 0)
        {
            continue;
        }
        double dx = p.x;
        double dy = p.y;
        double dz = p.z;
        if (has_track_){
            // 已锁定：只匹配颜色和大小一致的检测
            if (detection.is_red != target_is_red_ ||detection.is_large_armor != target_is_large_){
                continue;
            }
            // 与当前预测位置比较
            dx -= kf_.statePre.at<float>(0);
            dy -= kf_.statePre.at<float>(1);
            dz -= kf_.statePre.at<float>(2);
        }
        const double distance =std::sqrt(dx * dx + dy * dy + dz * dz);
        if (has_track_ && distance > max_match_distance_)
            continue;
        // 无轨迹时：选离相机最近的
        // 有轨迹时：选离预测位置最近的
        if (distance < best_distance){
            best_distance = distance;
            selected = &detection;
        }
    }
    const bool matched = (selected != nullptr);
    if (matched){
        if (!has_track_){
            init_filter(*selected, stamp);
        }
        else{
            const auto& p = selected->pose.position;
            cv::Mat measurement = (cv::Mat_<float>(3, 1) <<p.x, p.y, p.z);
            kf_.correct(measurement);
            last_match_stamp_ = stamp;
            orientation_ = selected->pose.orientation;
        }
    }
    else if (has_track_){
        // 没有观测：将预测结果作为这一帧的最终估计
        kf_.statePre.copyTo(kf_.statePost);
        kf_.errorCovPre.copyTo(kf_.errorCovPost);
    }
    if (has_track_){
        publish_result(msg->header, matched);
    }
    else{
        clear_visualization(msg->header);
    }
}
void Tracker::publish_result(const std_msgs::Header& header,bool matched){
    const cv::Mat& state = kf_.statePost;
    ft_detection::track output;
    output.header = header;
    output.id = track_id_;
    output.tracking = matched;
    // 当前滤波位置
    output.position.x = state.at<float>(0);
    output.position.y = state.at<float>(1);
    output.position.z = state.at<float>(2);
    // 当前滤波速度
    output.velocity.x = state.at<float>(3);
    output.velocity.y = state.at<float>(4);
    output.velocity.z = state.at<float>(5);
    // 提前量
    output.position_predict.x =output.position.x + output.velocity.x * flight_time_;
    output.position_predict.y =output.position.y + output.velocity.y * flight_time_;
    output.position_predict.z =output.position.z + output.velocity.z * flight_time_;
    pub_.publish(output);
    // 未来位置：黄色球体 Marker
    visualization_msgs::Marker marker_p;
    marker_p.header = header;
    marker_p.ns = "position_predict";
    marker_p.id = 0;
    marker_p.type = visualization_msgs::Marker::SPHERE;
    marker_p.action = visualization_msgs::Marker::ADD;
    marker_p.pose.position = output.position_predict;
    marker_p.pose.orientation.w = 1.0;
    // 球体直径8cm
    marker_p.scale.x = 0.08;
    marker_p.scale.y = 0.08;
    marker_p.scale.z = 0.08;
    marker_p.color.r = 1.0;
    marker_p.color.g = 1.0;
    marker_p.color.b = 0.0;
    marker_p.color.a = 1.0;
    marker_p.lifetime = ros::Duration(lost_timeout_);
    marker_pub_.publish(marker_p);
    // 当前位置：蓝色球体 Marker
    visualization_msgs::Marker marker_c;
    marker_c.header = header;
    marker_c.ns = "current_position";
    marker_c.id = 0;
    marker_c.type = visualization_msgs::Marker::SPHERE;
    marker_c.action = visualization_msgs::Marker::ADD;
    marker_c.pose.position.x=state.at<float>(0);
    marker_c.pose.position.y=state.at<float>(1);
    marker_c.pose.position.z=state.at<float>(2);
    marker_c.pose.orientation.w = 1.0;
    // 球体直径5cm
    marker_c.scale.x = 0.05;
    marker_c.scale.y = 0.05;
    marker_c.scale.z = 0.05;
    marker_c.color.r = 0.0;
    marker_c.color.g = 1.0;
    marker_c.color.b = 0.0;
    marker_c.color.a = 1.0;
    marker_c.lifetime = ros::Duration(lost_timeout_);
    marker_pub_.publish(marker_c);
}
void Tracker::clear_visualization(const std_msgs::Header& header){
    visualization_msgs::Marker marker;
    marker.header = header;
    marker.id = 0;
    marker.action = visualization_msgs::Marker::DELETE;
    marker.ns = "position_predict";
    marker_pub_.publish(marker);
    marker.ns = "current_position";
    marker_pub_.publish(marker);
}
int main(int argc, char** argv){
    ros::init(argc, argv, "tracker");
    Tracker tracker;
    ros::spin();
    return 0;
}