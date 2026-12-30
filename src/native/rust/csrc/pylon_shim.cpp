/** @file pylon_shim.cpp
 *  @brief Thin RAII C ABI wrapper around the Basler Pylon C++ camera API.
 */
#include "pylon_shim.hpp"

#include <pylon/PylonIncludes.h>

#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>

namespace {

std::mutex g_mutex;
std::unique_ptr<Pylon::CInstantCamera> g_camera;
bool g_initialized = false;

}  // namespace

extern "C" int edgesync_pylon_init(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_initialized) {
        Pylon::PylonInitialize();
        g_initialized = true;
    }
    return 0;
}

extern "C" int edgesync_pylon_open(int width, int height, double fps) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_initialized) {
        Pylon::PylonInitialize();
        g_initialized = true;
    }
    try {
        if (g_camera) {
            g_camera->StopGrabbing();
            g_camera->Close();
            g_camera.reset();
        }
        auto camera = std::make_unique<Pylon::CInstantCamera>(
            Pylon::CTlFactory::GetInstance().CreateFirstDevice());
        camera->Open();
        camera->Width.SetValue(static_cast<std::int64_t>(width), false);
        camera->Height.SetValue(static_cast<std::int64_t>(height), false);
        camera->PixelFormat.SetValue("Mono8");
        camera->GainAuto.SetValue("Off");
        camera->ExposureAuto.SetValue("Off");
        camera->TriggerMode.SetValue("Off");
        if (fps > 0.0) {
            camera->AcquisitionFrameRateEnable.SetValue(true);
            camera->AcquisitionFrameRate.SetValue(fps);
        }
        camera->StartGrabbing(Pylon::GrabStrategy_LatestImageOnly);
        g_camera = std::move(camera);
        return 0;
    } catch (const Pylon::GenericException&) {
        return -1;
    }
}

extern "C" int edgesync_pylon_grab(unsigned char* out,
                                   unsigned long capacity,
                                   unsigned long* size,
                                   unsigned long long* timestamp_ns) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_camera || !out || !size || !timestamp_ns) {
        return -1;
    }
    try {
        Pylon::CGrabResultPtr result;
        if (!g_camera->RetrieveResult(1000, result,
                                      Pylon::TimeoutHandling_Return) ||
            !result.IsValid() || !result.GrabSucceeded()) {
            return -1;
        }
        const std::size_t payload = result->GetPayloadSize();
        if (payload > capacity) {
            return -2;
        }
        const std::uint8_t* source =
            static_cast<const std::uint8_t*>(result->GetBuffer());
        std::memcpy(out, source, payload);
        *size = static_cast<unsigned long>(payload);
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        *timestamp_ns = static_cast<unsigned long long>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        return 0;
    } catch (const Pylon::GenericException&) {
        return -1;
    }
}

extern "C" int edgesync_pylon_close(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_camera) {
        return 0;
    }
    try {
        if (g_camera->IsGrabbing()) {
            g_camera->StopGrabbing();
        }
        g_camera->Close();
    } catch (const Pylon::GenericException&) {
        g_camera.reset();
        return -1;
    }
    g_camera.reset();
    return 0;
}

extern "C" int edgesync_pylon_shutdown(void) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_camera) {
        try {
            if (g_camera->IsGrabbing()) {
                g_camera->StopGrabbing();
            }
            g_camera->Close();
        } catch (const Pylon::GenericException&) {
        }
        g_camera.reset();
    }
    if (g_initialized) {
        Pylon::PylonTerminate();
        g_initialized = false;
    }
    return 0;
}
