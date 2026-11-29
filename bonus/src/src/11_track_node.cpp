#include "bonus/11_track_node.hpp"
#include <Eigen/Geometry>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/opencv.hpp>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
EkfTrackNode::EkfTrackNode(): nnh("~"),it_(nh_),ekf_(readParameters()){
    nnh.param("lead_time", lead_time_, 0.1);
    nnh.param("lost_timeout", lost_timeout_, 0.3);
    nnh.param("position_gate", position_gate_, 0.25);
    nnh.param("yaw_gate", yaw_gate_, 0.55);
    detection_sub_ = nh_.subscribe("/ft/detection", 10,&EkfTrackNode::detectionCallback, this);
    camera_sub_ = nh_.subscribe("/hk_camera/camera_info", 1,&EkfTrackNode::cameraCallback, this);
    image_sub_ = it_.subscribe("/hk_camera/image_raw", 10,&EkfTrackNode::imageCallback, this,image_transport::TransportHints("compressed", ros::TransportHints(), nnh));
    marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/ft/11_ekf/marker", 10);
    image_pub_ = it_.advertise("/ft/11_ekf/image", 1);
    target_pub_=nh_.advertise<ft_detection::TargetSelect>("/ft/target_",1);
}
RotatingArmorEkf::Parameters EkfTrackNode::readParameters(){
    RotatingArmorEkf::Parameters p;
    nnh.param("radius_1", p.radius_1, p.radius_1);
    nnh.param("radius_2", p.radius_2, p.radius_2);
    nnh.param("min_radius", p.min_radius, p.min_radius);
    nnh.param("max_radius", p.max_radius, p.max_radius);
    nnh.param("initial_height_difference",p.initial_height_difference,p.initial_height_difference);
    nnh.param("acceleration_std",p.acceleration_std,p.acceleration_std);
    nnh.param("angular_acceleration_std",p.angular_acceleration_std,p.angular_acceleration_std);
    nnh.param("radius_noise_std",p.radius_noise_std,p.radius_noise_std);
    nnh.param("height_difference_noise_std",p.height_difference_noise_std,p.height_difference_noise_std);
    nnh.param("initial_center_std",p.initial_center_std,p.initial_center_std);
    nnh.param("initial_unseen_height_std",p.initial_unseen_height_std,p.initial_unseen_height_std);
    nnh.param("initial_radius_std",p.initial_radius_std,p.initial_radius_std);
    nnh.param("measurement_std_x",p.measurement_std(0),p.measurement_std(0));
    nnh.param("measurement_std_y",p.measurement_std(1),p.measurement_std(1));
    nnh.param("measurement_std_z",p.measurement_std(2),p.measurement_std(2));
    nnh.param("measurement_yaw_std",p.measurement_std(3),p.measurement_std(3));
    return p;
}
Eigen::Vector3d EkfTrackNode::toTracking(const Eigen::Vector3d& point){
    // 相机：右、下、前；EKF：前、左、上。
    return {point.z(), -point.x(), -point.y()};
}
//变换回相机坐标系
geometry_msgs::Point EkfTrackNode::toCamera(const Eigen::Vector3d& point){
    geometry_msgs::Point result;
    result.x = -point.y();
    result.y = -point.z();
    result.z = point.x();
    return result;
}
bool EkfTrackNode::getObservation(const geometry_msgs::Pose& pose,Observation& observation) const{
    const Eigen::Vector3d position(pose.position.x,pose.position.y,pose.position.z);
    Eigen::Quaterniond rotation(pose.orientation.w,pose.orientation.x,pose.orientation.y,pose.orientation.z);
    rotation.normalize();
    // 与PnP模板对应，局部外法向取 -Z。
    const Eigen::Vector3d normal = toTracking(rotation * Eigen::Vector3d(0.0, 0.0, -1.0));
    if (normal.head<2>().norm() < 1e-6) {
        return false;
    }
    observation.head<3>() = toTracking(position);
    observation(3) = std::atan2(normal.y(), normal.x());
    return true;
}
void EkfTrackNode::detectionCallback(const ft_detection::DetectionFrame::ConstPtr& msg){
    if (msg->header.frame_id.empty()) {
        return;
    }
    const ros::Time stamp = msg->header.stamp;
    const bool have_previous = !last_header_.frame_id.empty();
    // 时间倒退或参考坐标系变化，旧轨迹不能直接沿用。
    if (have_previous &&(stamp < last_header_.stamp ||msg->header.frame_id != last_header_.frame_id)) {
        tracking_ = false;
        current_slot_ = 0;
        predictions_.clear();
    } 
    else if (have_previous && stamp == last_header_.stamp) {
        return;
    }
    // 超时意味着旧轨迹失效
    if (tracking_ &&(stamp - last_seen_).toSec() > lost_timeout_) {
        tracking_ = false;
    }
    if (tracking_) {
        const double dt =(stamp - last_header_.stamp).toSec();
        ekf_.predict(dt);
    }
    last_header_ = msg->header;
    last_receive_ = ros::Time::now();
    std::vector<Observation> observations;
    std::vector<bool> colors;
    for (const auto& detection : msg->detections) {
        Observation observation;
        if (getObservation(detection.pose, observation) && observation.allFinite()) {
            observations.push_back(observation);
            colors.push_back(detection.is_red);
        }
    }
    bool measured = false;
    if (!tracking_ && !observations.empty()) {
        int selected = 0;
        for (int i = 1;i <observations.size();++i) {
            if (observations[i].head<3>().squaredNorm()<observations[selected].head<3>().squaredNorm()) {
                selected = i;
            }
        }
        // 只有建立新轨迹时才初始化。
        ekf_.initialize(observations[selected]);
        current_slot_ = 0;
        target_id_ = next_target_id_++;
        tracked_red_ = colors[selected];
        last_seen_ = stamp;
        tracking_ = true;
        measured = true;
    } 
    else if (tracking_) {
        //当前编号下的 0 号板。
        int main_candidate = -1;
        double main_score = std::numeric_limits<double>::infinity();
        // 相邻板中分数最小的候选。
        int second_candidate = -1;
        int second_slot = -1;
        double second_score = std::numeric_limits<double>::infinity();
        // 返回关联分数；不通过门限则返回无穷大。
        const auto matchScore = [&](int index, int slot) -> double {
            if (colors[index] != tracked_red_) {
                return std::numeric_limits<double>::infinity();
            }
            const Observation residual =ekf_.innovation(observations[index], slot);
            if (!residual.allFinite()) {
                return std::numeric_limits<double>::infinity();
            }
            const double distance = residual.head<3>().norm();
            const double yaw_error = std::abs(residual(3));
            if (distance >= position_gate_ || yaw_error >= yaw_gate_) {
                return std::numeric_limits<double>::infinity();
            }
            const double position_score = distance / position_gate_;
            const double angle_score = yaw_error / yaw_gate_;
            return position_score * position_score + angle_score * angle_score;
        };
        // 1. 先寻找旧 0 号板。
        for (int i = 0; i <observations.size(); ++i) {
            const double score = matchScore(i, 0);
            if (score < main_score) {
                main_score = score;
                main_candidate = i;
            }
        }
        // 2. 寻找相邻板。即使旧 0 号板没找到，也继续搜索。
        for (int i = 0; i < observations.size(); ++i) {
            // 同一个观测不能同时用于两块板。
            if (i == main_candidate) {
                continue;
            }
            for (int slot : {1, 3}) {
                const double score = matchScore(i, slot);
                if (score < second_score) {
                    second_score = score;
                    second_candidate = i;
                    second_slot = slot;
                }
            }
        }
        // 3. 旧 0 号板通过门限：保持跟踪它。
        if (main_candidate >= 0) {
            measured = ekf_.update(observations[main_candidate], 0);
            if (measured) {
                // matchScore 已经检查位置和角度门限。
                // 找到有效候选就参与更新
                if (second_candidate >= 0) {
                    const bool second_updated = ekf_.update(observations[second_candidate], second_slot);
                    if (!second_updated) {
                        ROS_WARN_THROTTLE(1.0, "Secondary armor update failed");
                    }
                }
                // 两块板参与估计，但跟踪输出仍是旧 0 号板。
                current_slot_ = 0;
                last_seen_ = stamp;
            } 
            else {
                ROS_WARN_THROTTLE(1.0, "Primary armor update failed");
            }
        }
        // 4. 旧 0 号板没有有效匹配：由通过门限的候选板接替。
        else if (second_candidate >= 0) {
            measured = ekf_.update(observations[second_candidate], second_slot);
            if (measured) {
                ekf_.rebaseSlot(second_slot);
                current_slot_ = 0;
                last_seen_ = stamp;
            } 
            else {
                ROS_WARN_THROTTLE(1.0, "Replacement armor update failed");
            }
        }
    }
    Prediction prediction;
    prediction.header = msg->header;
    prediction.measured = measured;
    // 避免依赖结构体中 bool 成员的默认初始化。
    prediction.current_visible = false;
    prediction.visible = false;
    prediction.center_visible = false;
    if (tracking_) {
        const Observation current =ekf_.plate(current_slot_, 0.0);
        const Observation future =ekf_.plate(current_slot_, lead_time_);
        const Eigen::Vector3d center =ekf_.center();
        prediction.current = toCamera(current.head<3>());
        prediction.point = toCamera(future.head<3>());
        prediction.center = toCamera(center);
        const auto validCameraPoint =
            [](const geometry_msgs::Point& p) {
                return std::isfinite(p.x) &&
                       std::isfinite(p.y) &&
                       std::isfinite(p.z) &&
                       p.z > 0.0;
            };

        prediction.current_visible =current.allFinite() &&validCameraPoint(prediction.current);
        prediction.visible =future.allFinite() &&validCameraPoint(prediction.point);
        prediction.center_visible =center.allFinite() &&validCameraPoint(prediction.center);
    }
    publishMarker(prediction);
    ft_detection::TargetSelect target_msg;
    target_msg.header = msg->header;
    // valid 表示轨迹仍有效，包含短暂漏检期间。
    target_msg.valid = tracking_;
    if (tracking_) {
        target_msg.target_id = target_id_;
        target_msg.position = prediction.current;
        target_msg.position_predict = prediction.point;
        target_msg.position_center = prediction.center;
        target_msg.radius_1 =ekf_.state()(9);
        target_msg.radius_2 = ekf_.state()(10);
    } 
    else {
        target_msg.target_id = 0;
    }
    target_pub_.publish(target_msg);
    predictions_[stamp] = prediction;
    drawImage(stamp);
    while (predictions_.size() > 40) {
        predictions_.erase(predictions_.begin());
    }
}
void EkfTrackNode::publishMarker(const Prediction& prediction){
    const auto publishSphere =
        [&](const char* name,
            const geometry_msgs::Point& position,
            bool visible,
            double r,
            double g,
            double b,
            double diameter)
    {
        visualization_msgs::Marker marker;
        marker.header = prediction.header;
        marker.ns = name;
        marker.id = 0;
        marker.type = visualization_msgs::Marker::SPHERE;
        marker.action = visible?visualization_msgs::Marker::ADD:visualization_msgs::Marker::DELETE;
        marker.pose.position = position;
        marker.pose.orientation.w = 1.0;
        marker.scale.x = diameter;
        marker.scale.y = diameter;
        marker.scale.z = diameter;
        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        marker.color.a = prediction.measured ? 1.0 : 0.35;
        marker_pub_.publish(marker);
    };
    // 黄色：未来装甲板中心。
    publishSphere("ekf_prediction",prediction.point,prediction.visible,1.0, 1.0, 0.0,0.06);
    // 绿色：当前滤波后的装甲板中心。
    publishSphere("ekf_current",prediction.current,prediction.current_visible,0.0, 1.0, 0.0,0.08);
    // 蓝色：当前车体中心。
    publishSphere("ekf_center",prediction.center,prediction.center_visible,0.0, 0.0, 1.0,0.10);
}

void EkfTrackNode::cameraCallback(const sensor_msgs::CameraInfo::ConstPtr& msg){
    camera_info_ = msg;
}
void EkfTrackNode::imageCallback(const sensor_msgs::Image::ConstPtr& msg){
    if (msg->header.stamp < last_image_stamp_) {
        images_.clear();
    }
    last_image_stamp_ = msg->header.stamp;
    images_[msg->header.stamp] = msg;
    drawImage(msg->header.stamp);
    if (images_.size() > 40) {
        images_.erase(images_.begin());
    }
}
void EkfTrackNode::drawImage(const ros::Time& stamp){
    const auto image_it = images_.find(stamp);
    const auto prediction_it = predictions_.find(stamp);
    if (image_it == images_.end() || prediction_it == predictions_.end()) {
        return;
    }
    const auto image_msg = image_it->second;
    const Prediction prediction = prediction_it->second;
    images_.erase(image_it);
    predictions_.erase(prediction_it);
    try {
        auto cv_image = cv_bridge::toCvCopy(image_msg, sensor_msgs::image_encodings::BGR8);
        cv::Mat& image = cv_image->image;
        // 相机内参与图像、三维点的坐标系必须对应。
        const bool camera_ready =
            camera_info_ &&
            prediction.header.frame_id == camera_info_->header.frame_id &&
            camera_info_->K[0] > 0.0 &&
            camera_info_->K[4] > 0.0 &&
            camera_info_->width == static_cast<unsigned int>(image.cols) &&
            camera_info_->height == static_cast<unsigned int>(image.rows);
        if (camera_ready) {
            cv::Matx33d K;
            for (int i = 0; i < 9; ++i) {
                K(i / 3, i % 3) = camera_info_->K[i];
            }
            const cv::Mat D(camera_info_->D, true);
            const cv::Vec3d zero(0.0, 0.0, 0.0);
            // 将一个相机坐标系中的三维点投影并绘制到图片。
            const auto drawPoint = [&](const geometry_msgs::Point& point,const cv::Scalar& color,const char* label,int thickness){
                if (!std::isfinite(point.x) ||
                    !std::isfinite(point.y) ||
                    !std::isfinite(point.z) ||
                    point.z <= 0.0) {
                    return;
                }
                const std::vector<cv::Point3d> points{cv::Point3d(point.x, point.y, point.z)};
                std::vector<cv::Point2d> pixels;
                cv::projectPoints(points, zero, zero, K, D, pixels);
                if (pixels.empty()) {
                    return;
                }
                const auto& pixel = pixels.front();
                if (!std::isfinite(pixel.x) ||
                    !std::isfinite(pixel.y) ||
                    pixel.x < 0.0 || pixel.x > image.cols - 1 ||
                    pixel.y < 0.0 || pixel.y > image.rows - 1) {
                    return;
                }
                const cv::Point position(cvRound(pixel.x), cvRound(pixel.y));
                cv::circle(image, position, 6,color, thickness, cv::LINE_AA);
                cv::putText(image,label,position + cv::Point(9, -9),cv::FONT_HERSHEY_SIMPLEX,0.5,color,1,cv::LINE_AA);
            };
            const int thickness =prediction.measured ? cv::FILLED : 2;
            // 蓝色：当前车体中心。
            if (prediction.center_visible) {
                drawPoint(prediction.center,cv::Scalar(255, 0, 0),"center",thickness);
            }
            // 黄色：T 秒后的装甲板预测位置。
            if (prediction.visible) {
                drawPoint(prediction.point,cv::Scalar(0, 255, 255),"predict",thickness);
            }
        }
        image_pub_.publish(cv_image->toImageMsg());
    } 
    catch (const cv_bridge::Exception& e) {
        ROS_ERROR_THROTTLE(2.0, "Image conversion: %s", e.what());
    } 
    catch (const cv::Exception& e) {
        ROS_ERROR_THROTTLE(2.0, "Point projection: %s", e.what());
    }
}

int main(int argc, char** argv){
    ros::init(argc, argv, "ekf_track_node");
    try {
        EkfTrackNode node;
        ros::spin();
    } catch (const std::exception& e) {
        ROS_FATAL("%s", e.what());
        return 1;
    }
    return 0;
}