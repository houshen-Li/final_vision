#include "ft_tracker/ekf_track_node.hpp"

#include <Eigen/Geometry>
#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/opencv.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

EkfTrackNode::EkfTrackNode(): pnh_("~"),it_(nh_),ekf_(readParameters()){
    pnh_.param("lead_time", lead_time_, 0.1);
    pnh_.param("lost_timeout", lost_timeout_, 0.3);
    pnh_.param("position_gate", position_gate_, 0.25);
    pnh_.param("yaw_gate", yaw_gate_, 0.55);

    detection_sub_ = nh_.subscribe("/ft/detection", 10,&EkfTrackNode::detectionCallback, this);
    camera_sub_ = nh_.subscribe("/hk_camera/camera_info", 1,&EkfTrackNode::cameraCallback, this);
    image_sub_ = it_.subscribe("/hk_camera/image_raw", 10,&EkfTrackNode::imageCallback, this,image_transport::TransportHints("compressed", ros::TransportHints(), pnh_));

    marker_pub_ = nh_.advertise<visualization_msgs::Marker>("/ft/ekf/marker", 10);
    image_pub_ = it_.advertise("/ft/ekf/image", 1);
    timer_ = nh_.createTimer(ros::Duration(0.05),&EkfTrackNode::timeoutCallback, this);
}

RotatingArmorEkf::Parameters EkfTrackNode::readParameters()
{
    RotatingArmorEkf::Parameters params;

    pnh_.param("radius", params.radius, 0.5);
    pnh_.param("acceleration_std", params.acceleration_std, 3.0);
    pnh_.param(
        "angular_acceleration_std",
        params.angular_acceleration_std, 15.0);

    pnh_.param(
        "measurement_std_x", params.measurement_std(0), 0.03);
    pnh_.param(
        "measurement_std_y", params.measurement_std(1), 0.03);
    pnh_.param(
        "measurement_std_z", params.measurement_std(2), 0.05);
    pnh_.param(
        "measurement_yaw_std", params.measurement_std(3), 0.15);
    return params;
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

    // 与你当前的 PnP 模板对应，局部外法向取 -Z。
    const Eigen::Vector3d normal = toTracking(rotation * Eigen::Vector3d(0.0, 0.0, -1.0));

    if (normal.head<2>().norm() < 1e-6) {
        return false;
    }

    observation.head<3>() = toTracking(position);
    observation(3) = std::atan2(normal.y(), normal.x());

    return true;
}

double EkfTrackNode::facingScore(const Observation& observation) const{
    const Eigen::Vector3d position = observation.head<3>();

    if (!observation.allFinite() || position.x() <= 0.0) {
        return -1.0;
    }

    const Eigen::Vector3d normal(
        std::cos(observation(3)),
        std::sin(observation(3)),
        0.0);

    // 板外法向与“板指向相机”的方向越接近，分数越大。
    return normal.dot(-position.normalized());
}

void EkfTrackNode::detectionCallback(const ft_detection::DetectionFrame::ConstPtr& msg){
    const ros::Time stamp = msg->header.stamp;

    if (stamp < last_header_.stamp ||msg->header.frame_id != last_header_.frame_id) {
        tracking_ = false;
        predictions_.clear();
    } 
    else if (stamp == last_header_.stamp) {
        return;
    }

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
        ROS_INFO(
        "input stamp=%.6f id=%u large=%d "
        "camera_position=(%.3f, %.3f, %.3f)",
        msg->header.stamp.toSec(),
        static_cast<unsigned int>(detection.id),
        static_cast<int>(detection.is_large_armor),
        detection.pose.position.x,
        detection.pose.position.y,
        detection.pose.position.z);
        Observation observation;
        if (getObservation(detection.pose, observation)) {
            observations.push_back(observation);
            colors.push_back(detection.is_red);
        }
    }

    bool measured = false;

    if (!tracking_ && !observations.empty()) {
        int selected = 0;

        for (int i = 1; i < static_cast<int>(observations.size()); ++i) {
            //找出距离最近的
            if (observations[i].head<3>().norm() < observations[selected].head<3>().norm()){
                selected = i;
            }
        }

        ekf_.initialize(observations[selected]);

        tracked_red_ = colors[selected];
        last_seen_ = stamp;
        tracking_ = true;
        measured = true;
    } 
    else if (tracking_) {
        // 正常关联：寻找与当前板位置最近的同色观测。
        // 先筛选位置、角度都合格的观测，再选择最合适的当前板。
        int best_current = -1;

        double best_score =std::numeric_limits<double>::infinity();

        for (int i = 0;i < static_cast<int>(observations.size());++i) {
            if (colors[i] != tracked_red_ ||!observations[i].allFinite()) {
                continue;
            }

            const Observation residual =ekf_.innovation(observations[i]);

            if (!residual.allFinite()) {
                continue;
            }

            const double distance = residual.head<3>().norm();
            const double yaw_error = std::abs(residual(3));

            if (distance >= position_gate_ ||yaw_error >= yaw_gate_) {
                continue;
            }

            const double position_score = distance / position_gate_;
            const double angle_score = yaw_error / yaw_gate_;

            const double score =position_score * position_score +angle_score * angle_score;

            if (score < best_score) {
                best_score = score;
                best_current = i;
            }
        }

        if (best_current >= 0) {
            measured = ekf_.update(observations[best_current]);

            if (!measured) {
                ROS_WARN("Current armor matched, but EKF update failed");
            }
        }

        // 当前板关联失败后，选择最合适的其他板位。
        if (!measured) {
            int best_candidate = -1;
            int best_slot = -1;

            double best_score = std::numeric_limits<double>::infinity();

            for (int i = 0;i < static_cast<int>(observations.size());++i) {
                if (colors[i] != tracked_red_ ||!observations[i].allFinite()) {
                    continue;
                }

                // 1、3：相邻板；2：对面的板。
                for (int slot : {1, 2, 3}) {
                    const Observation predicted = ekf_.plate(slot);
                    const double distance =(observations[i].head<3>() -predicted.head<3>()).norm();
                    const double angle_difference =observations[i](3) - predicted(3);

                    const double yaw_error = std::abs(std::atan2(std::sin(angle_difference),std::cos(angle_difference)));

                    // 超过门限，不参与竞争。
                    if (distance >= position_gate_ ||yaw_error >= yaw_gate_) {
                        continue;
                    }
                    const double position_score =distance / position_gate_;
                    const double angle_score =yaw_error / yaw_gate_;
                    const double score =position_score * position_score +angle_score * angle_score;

                    if (score < best_score) {
                        best_score = score;
                        best_candidate = i;
                        best_slot = slot;
                    }
                }
            }

            if (best_candidate >= 0) {
                ekf_.handleArmorJump(observations[best_candidate],position_gate_,best_slot);
                measured = true;
            }
        }

        if (measured) {
            last_seen_ = stamp;
        }
    }

    Prediction prediction;
    prediction.header = msg->header;
    prediction.measured = measured;

    if (tracking_) {
        // 当前时刻的装甲板位置：已经经过本帧 EKF 更新。
        const Observation current = ekf_.plate(0, 0.0);

        // T 秒后的同一块装甲板位置。
        const Observation future = ekf_.plate(0, lead_time_);

        // 当前车体中心。
        const Eigen::Vector3d center = ekf_.center();

        prediction.current = toCamera(current.head<3>());
        prediction.point = toCamera(future.head<3>());
        prediction.center = toCamera(center);

        prediction.current_visible =current.allFinite() && prediction.current.z > 0.0;

        prediction.visible =future.allFinite() && prediction.point.z > 0.0;

        prediction.center_visible =center.allFinite() && prediction.center.z > 0.0;
            
    }

    publishMarker(prediction);

    predictions_[stamp] = prediction;
    drawImage(stamp);

    if (predictions_.size() > 40) {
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

        marker.action = visible
            ? visualization_msgs::Marker::ADD
            : visualization_msgs::Marker::DELETE;

        marker.pose.position = position;
        marker.pose.orientation.w = 1.0;

        marker.scale.x = diameter;
        marker.scale.y = diameter;
        marker.scale.z = diameter;

        // RViz 的颜色顺序是 RGB。
        marker.color.r = r;
        marker.color.g = g;
        marker.color.b = b;
        marker.color.a = prediction.measured ? 1.0 : 0.35;

        marker_pub_.publish(marker);
    };

    // 黄色：未来装甲板中心。
    // 保留原来的 namespace，避免旧黄色球残留。
    publishSphere(
        "ekf_prediction",
        prediction.point,
        prediction.visible,
        1.0, 1.0, 0.0,
        0.06);

    // 绿色：当前滤波后的装甲板中心。
    publishSphere(
        "ekf_current",
        prediction.current,
        prediction.current_visible,
        0.0, 1.0, 0.0,
        0.08);

    // 蓝色：当前车体中心。
    publishSphere(
        "ekf_center",
        prediction.center,
        prediction.center_visible,
        0.0, 0.0, 1.0,
        0.10);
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
void EkfTrackNode::timeoutCallback(const ros::TimerEvent&){
    if (!tracking_) {
        return;
    }

    const ros::Time now = ros::Time::now();

    if (now >= last_receive_ &&(now - last_receive_).toSec() <= lost_timeout_) {
        return;
    }

    tracking_ = false;

    Prediction prediction;
    prediction.header = last_header_;
    publishMarker(prediction);
}

int main(int argc, char** argv)
{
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