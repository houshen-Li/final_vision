#include "bonus/Input_img_nodelet.hpp"
#include "bonus/track_nodelet.hpp"
#include "bonus/sim_tracker_nodelet.hpp"
#include "bonus/ekf_tracker_nodelet.hpp"
#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <memory>
namespace vision_nodelet {

class InputImgNodelet : public nodelet::Nodelet {
private:
    void onInit() override {
        input_.reset(new Input_img(getNodeHandle(),getPrivateNodeHandle()));
        NODELET_INFO("InputImgNodelet initialized");
    }
    std::unique_ptr<Input_img> input_;
};

class TrackNodelet : public nodelet::Nodelet {
private:
    void onInit() override {
        input_.reset(new TrackNode(getNodeHandle(),getPrivateNodeHandle()));
        NODELET_INFO("InputImgNodelet initialized");
    }
    std::unique_ptr<TrackNode> input_;
};


class TrackerNodelet : public nodelet::Nodelet {
private:
    void onInit() override {
        input_.reset(new Tracker(getNodeHandle(),getPrivateNodeHandle()));
        NODELET_INFO("InputImgNodelet initialized");
    }
    std::unique_ptr<Tracker> input_;
};

class EKFTrackerNodelet : public nodelet::Nodelet {
private:
    void onInit() override {
        input_.reset(new EkfTrackNode(getNodeHandle(),getPrivateNodeHandle()));
        NODELET_INFO("InputImgNodelet initialized");
    }
    std::unique_ptr<EkfTrackNode> input_;
};

} 
PLUGINLIB_EXPORT_CLASS(
    vision_nodelet::InputImgNodelet,
    nodelet::Nodelet
)
PLUGINLIB_EXPORT_CLASS(
    vision_nodelet::TrackNodelet,
    nodelet::Nodelet
)
PLUGINLIB_EXPORT_CLASS(
    vision_nodelet::TrackerNodelet,
    nodelet::Nodelet
)
PLUGINLIB_EXPORT_CLASS(
    vision_nodelet::EKFTrackerNodelet,
    nodelet::Nodelet
)