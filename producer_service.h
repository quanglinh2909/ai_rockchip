#ifndef PRODUCER_SERVICE_H
#define PRODUCER_SERVICE_H

#include <stdatomic.h>

int rkmpp_rgb_producer_run_embedded(const char *config_path, const char *status_path);
int rkmpp_rgb_producer_run_single_camera_service(const char *uri,
                                                 int camera_id,
                                                 const char *camera_name,
                                                 const char *status_path,
                                                 atomic_bool *stop_requested);
void rkmpp_rgb_producer_request_stop(void);

#endif
