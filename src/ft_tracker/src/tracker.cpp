#include"ft_tracker/tracker.hpp"
#include<cmath>
#include<algorithm>
#include <stdexcept>
Tracker::Tracker() : nh(), nnh("~")
{
    std::string sub_topic;
    std::string pub_topic;
    int queue_size;

    nnh.param<int>("queue_size", queue_size, 1);
    nnh.param<std::string>("tracker_topic", sub_topic, "/ft/detection");
    nnh.param<std::string>("pub_topic", pub_topic, "/ft/track");
    nnh.param<double>("max_match_distance", max_match_distance_, 0.5);
    nnh.param<double>("lost_timeout", lost_timeout_, 0.5);
    nnh.param<double>("measurement_std", measurement_std_, 0.03);
    nnh.param<double>("acceleration_std", acceleration_std_, 3.0);
    
    pub_ = nh.advertise<ft_detection::DetectionFrame>(pub_topic, queue_size);
    sub_ = nh.subscribe(sub_topic,queue_size,&Tracker::sub_tfCallback,this);

    poses_pub_ = nh.advertise<geometry_msgs::PoseArray>(
    "/ft/track_poses", queue_size);
}
Tracker::Track Tracker::create_track(const ft_detection::Detection&detection,const ros::Time&stamp){
    Track track;
    track.id=next_id_++;
    track.is_red=detection.is_red;
    track.is_large=detection.is_large_armor;
    track.last_match_stamp=stamp;
    track.kf.init(6,3);

    const auto&p=detection.pose.position;
    //初始化
    track.kf.statePost=(cv::Mat_<float>(6,1)<<p.x,p.y,p.z,0,0,0);
    //H阵
    track.kf.measurementMatrix=(cv::Mat_<float>(3,6)<<
        1,0,0,0,0,0,
        0,1,0,0,0,0,
        0,0,1,0,0,0);
    const float variance =static_cast<float>(measurement_std_ * measurement_std_);

    //R阵
    cv::setIdentity(track.kf.measurementNoiseCov,cv::Scalar(variance));
    //P阵
    track.kf.errorCovPost=cv::Mat::zeros(6,6,CV_32F);
    for(int i=0;i<3;i++){
        track.kf.errorCovPost.at<float>(i,i)=variance;
        track.kf.errorCovPost.at<float>(i+3,i+3)=1.0f;
    }
    return track;
}
void Tracker::predict_track(Track&track,float dt){
    //F阵，主对角线是1
    track.kf.transitionMatrix=cv::Mat::eye(6,6,CV_32F);
    for(int i=0;i<3;i++){
        track.kf.transitionMatrix.at<float>(i,i+3)=dt;
    }

    //Q阵
    const float q=static_cast<float>(acceleration_std_*acceleration_std_);
    const float dt2=dt*dt;
    const float dt3=dt2*dt;
    const float dt4=dt2*dt2;
    track.kf.processNoiseCov=cv::Mat::zeros(6,6,CV_32F);
    for(int i=0;i<3;i++){
        track.kf.processNoiseCov.at<float>(i,i)=q*dt4/4.0f;
        track.kf.processNoiseCov.at<float>(i,i+3)=q*dt3/2.0f;
        track.kf.processNoiseCov.at<float>(i+3,i)=q*dt3/2.0f;
        track.kf.processNoiseCov.at<float>(i+3,i+3)=q*dt2;
    }
    track.kf.predict();
}
void Tracker::sub_tfCallback(const ft_detection::DetectionFrame::ConstPtr&msg){
    const ros::Time stamp=msg->header.stamp;
    if(time_ready_&&(stamp<last_stamp_||msg->header.frame_id!=frame_id_)){
        tracks_.clear();
        time_ready_=false;
    }
    if(time_ready_&&stamp==last_stamp_)return;

    const float dt=time_ready_?static_cast<float>((stamp-last_stamp_).toSec()):0.0f;
    last_stamp_=stamp;
    frame_id_=msg->header.frame_id;
    time_ready_=true;

    //删除长时间没有匹配的目标
    tracks_.erase(std::remove_if(tracks_.begin(),tracks_.end(),[&](const Track&track){
        return (stamp-track.last_match_stamp).toSec()>lost_timeout_;
    }),tracks_.end());

    //所有就目标分别预测
    for(auto&track:tracks_){
        predict_track(track,dt);
    }

    //筛除无效检测，保存有效检测在原数组的的下标
    std::vector<size_t>valid_indices;
    for(size_t i=0;i<msg->detections.size();i++){
        const auto&p=msg->detections[i].pose.position;
        if(std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z)){
            valid_indices.push_back(i);
        }
    }
    //一个可能的旧目标-新检测匹配
    struct Match{
        size_t track_index;
        size_t detection_index;
        double distance;
    };
    std::vector<Match>matches;
    //计算所有允许的匹配
    for(size_t i=0;i<tracks_.size();i++){
        const auto&track=tracks_[i];
        const cv::Mat&prediction=track.kf.statePre;
        for(size_t j=0;j<valid_indices.size();j++){
            const auto&detection=msg->detections[valid_indices[j]];
            //只匹配颜色，大小一致的装甲板
            if(detection.is_red!=track.is_red||detection.is_large_armor!=track.is_large)continue;
            const auto&p=detection.pose.position;
            const double dx=p.x-prediction.at<float>(0);
            const double dy=p.y-prediction.at<float>(1);
            const double dz=p.z-prediction.at<float>(2);
            const double distance=std::sqrt(dx*dx+dy*dy+dz*dz);
            if(distance<=max_match_distance_){
                matches.push_back({i,j,distance});
            }
        }
    }
    //优先处理距离较近的匹配
    std::sort(matches.begin(),matches.end(),[](const Match&a,const Match&b){
        return a.distance<b.distance;
    });
    std::vector<bool>track_used(tracks_.size(),false);
    std::vector<bool>detection_used(valid_indices.size(),false);
    
    ft_detection::DetectionFrame output;
    output.header=msg->header;

    auto append_output=[&](const Track&track,const ft_detection::Detection&detection){
        ft_detection::Detection result=detection;
        result.id=track.id;
        result.pose.position.x=track.kf.statePost.at<float>(0);
        result.pose.position.y=track.kf.statePost.at<float>(1);
        result.pose.position.z=track.kf.statePost.at<float>(2);
        output.detections.push_back(result);
    };
    //一对一匹配，并更新对应滤波器
    for(auto&match:matches){
        if(track_used[match.track_index]||detection_used[match.detection_index]) continue;
        Track&track=tracks_[match.track_index];
        const auto&detection=msg->detections[valid_indices[match.detection_index]];
        const auto&p=detection.pose.position;
        cv::Mat measurement=(cv::Mat_<float>(3,1)<<p.x,p.y,p.z);
        track.kf.correct(measurement);
        track.last_match_stamp=stamp;
        track_used[match.track_index]=true;
        detection_used[match.detection_index]=true;
        append_output(track,detection);
    }
    //未匹配到旧目标，创建新轨迹
    for(size_t j=0;j<valid_indices.size();j++){
        if(detection_used[j])continue;
        const auto&detection=msg->detections[valid_indices[j]];
        tracks_.push_back(create_track(detection,stamp));
        append_output(tracks_.back(),detection);
    }
    pub_.publish(output);
    geometry_msgs::PoseArray poses;
    poses.header = output.header;

    for (const auto& detection : output.detections)
    {
        poses.poses.push_back(detection.pose);
    }

    poses_pub_.publish(poses);
}
int main(int argc, char** argv)
{
    ros::init(argc, argv, "tracker");

    Tracker tracker;

    ros::spin();
    return 0;
}