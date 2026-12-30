/** @file pylon_shim.hpp
 *  @brief Thin five-function C ABI wrapper around the Basler Pylon camera API.
 */
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Initialize the Pylon runtime.  @return 0 on success. */
int edgesync_pylon_init(void);

/** @brief Open the first Basler camera in Mono8 mode.
 *  @param width Expected width in pixels.
 *  @param height Expected height in pixels.
 *  @param fps Free-run frame rate.
 *  @return 0 on success. */
int edgesync_pylon_open(int width, int height, double fps);

/** @brief Grab one Mono8 frame into a caller buffer.
 *  @param out Destination buffer.
 *  @param capacity Destination capacity in bytes.
 *  @param size Written frame size in bytes.
 *  @param timestamp_ns Monotonic Pylon timestamp in nanoseconds.
 *  @return 0 on success. */
int edgesync_pylon_grab(unsigned char* out,
                        unsigned long capacity,
                        unsigned long* size,
                        unsigned long long* timestamp_ns);

/** @brief Stop grabbing and close the camera.  @return 0 on success. */
int edgesync_pylon_close(void);

/** @brief Terminate the Pylon runtime.  @return 0 on success. */
int edgesync_pylon_shutdown(void);

#ifdef __cplusplus
}
#endif
